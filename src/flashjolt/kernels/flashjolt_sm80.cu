typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;

static __device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

static __device__ __forceinline__ void cp_async16_z(uint32_t dst, const void* src, int pred) {
    int sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz));
}

static __device__ __forceinline__ void cp_async4_z(uint32_t dst, const void* src, int pred) {
    int sz = pred ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(src), "r"(sz));
}

static __device__ __forceinline__ void cp_async16_n(uint32_t dst, const void* src, int nbytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(nbytes));
}

static __device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

static __device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

static __device__ __forceinline__ void cp_async_wait_group1() {
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}

static __device__ __forceinline__ uint32_t shf_r16(uint32_t lo, uint32_t hi) {
    uint32_t d;
    asm("shf.r.wrap.b32 %0, %1, %2, 16;\n" : "=r"(d) : "r"(lo), "r"(hi));
    return d;
}

static __device__ __forceinline__ uint16_t f32_to_bf16_rn(float x) {
    uint16_t h;
    asm("cvt.rn.bf16.f32 %0, %1;\n" : "=h"(h) : "f"(x));
    return h;
}

static __device__ __forceinline__ void split3_bf16(float x, uint16_t& hi, uint16_t& mid, uint16_t& lo) {
    uint16_t h0 = f32_to_bf16_rn(x);
    float r1 = x - __uint_as_float(static_cast<uint32_t>(h0) << 16);
    uint16_t h1 = f32_to_bf16_rn(r1);
    float r2 = r1 - __uint_as_float(static_cast<uint32_t>(h1) << 16);
    uint16_t h2 = f32_to_bf16_rn(r2);
    hi = h0;
    mid = h1;
    lo = h2;
}

static __device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
}

static __device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
}

static __device__ __forceinline__ void mma_bf16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

static __device__ __forceinline__ void mma_fp16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

static __device__ __forceinline__ void mma_s8_m16n8k32(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

static __device__ __forceinline__ float neg_inf_f32() {
    return __uint_as_float(0xFF800000u);
}

static __device__ __forceinline__ float2 load_pair_f32(const void* base, int idx, int is_bf16) {
    if (is_bf16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(base) + idx;
        uint32_t w = *reinterpret_cast<const uint32_t*>(p);
        return make_float2(__uint_as_float((w & 0xFFFFu) << 16), __uint_as_float(w & 0xFFFF0000u));
    }
    const float* p = reinterpret_cast<const float*>(base) + idx;
    return *reinterpret_cast<const float2*>(p);
}

static __device__ __forceinline__ float load_scalar_f32(const void* base, int idx, int is_bf16) {
    if (is_bf16) {
        uint16_t h = reinterpret_cast<const uint16_t*>(base)[idx];
        return __uint_as_float(static_cast<uint32_t>(h) << 16);
    }
    return reinterpret_cast<const float*>(base)[idx];
}

static __device__ __forceinline__ uint32_t pack_i8x2_to_fp16x2(int8_t lo, int8_t hi) {
    uint16_t h0, h1;
    float f0 = static_cast<float>(lo);
    float f1 = static_cast<float>(hi);
    asm("cvt.rn.f16.f32 %0, %1;\n" : "=h"(h0) : "f"(f0));
    asm("cvt.rn.f16.f32 %0, %1;\n" : "=h"(h1) : "f"(f1));
    return static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
}

static __device__ __forceinline__ uint4 extract_u4_even(uint4 v0, uint4 vn, int rem) {
    uint32_t w0, w1, w2, w3, w4;
    int rw = rem >> 2;
    if (rw == 0) {
        w0 = v0.x; w1 = v0.y; w2 = v0.z; w3 = v0.w; w4 = vn.x;
    } else if (rw == 1) {
        w0 = v0.y; w1 = v0.z; w2 = v0.w; w3 = vn.x; w4 = vn.y;
    } else if (rw == 2) {
        w0 = v0.z; w1 = v0.w; w2 = vn.x; w3 = vn.y; w4 = vn.z;
    } else {
        w0 = v0.w; w1 = vn.x; w2 = vn.y; w3 = vn.z; w4 = vn.w;
    }
    if (rem & 2) {
        return make_uint4(shf_r16(w0, w1), shf_r16(w1, w2), shf_r16(w2, w3), shf_r16(w3, w4));
    }
    return make_uint4(w0, w1, w2, w3);
}

static __device__ __forceinline__ uint32_t mask_pair_u16(int c, int lim) {
    if (c + 2 <= lim) return 0xFFFFFFFFu;
    if (c + 1 == lim) return 0x0000FFFFu;
    return 0u;
}

static __device__ __forceinline__ uint4 mask_tail_u4(uint4 out, int c0, int rem_r) {
    out.x &= mask_pair_u16(c0 + 0, rem_r);
    out.y &= mask_pair_u16(c0 + 2, rem_r);
    out.z &= mask_pair_u16(c0 + 4, rem_r);
    out.w &= mask_pair_u16(c0 + 6, rem_r);
    return out;
}

static __device__ __forceinline__ uint4 load_u4_scalar_u16(
    const uint16_t* row_ptr, int c0, int rem_r
) {
    auto rd = [&](int c) -> uint32_t {
        return (c < rem_r) ? static_cast<uint32_t>(row_ptr[c]) : 0u;
    };
    return make_uint4(
        rd(c0 + 0) | (rd(c0 + 1) << 16),
        rd(c0 + 2) | (rd(c0 + 3) << 16),
        rd(c0 + 4) | (rd(c0 + 5) << 16),
        rd(c0 + 6) | (rd(c0 + 7) << 16)
    );
}

static __device__ __forceinline__ void load_uk_tile(
    uint8_t* uk_smem, const uint16_t* uk_ptr, int tid, int t0, int T, int r0, int token_rank_k, int& used_async
) {
    const int row = tid >> 2;
    const int ch = tid & 3;
    const int sch = ch ^ ((row >> 1) & 3);
    const int t_abs = t0 + row;
    const int rem_r = token_rank_k - r0;

    if (((token_rank_k & 7) == 0) && (rem_r >= 32)) {
        int valid = (t_abs < T) ? 1 : 0;
        int t_cl = valid ? t_abs : 0;
        const uint16_t* src = uk_ptr + static_cast<int64_t>(t_cl) * token_rank_k + r0 + ch * 8;
        cp_async16_z(smem_u32(uk_smem + row * 64 + sch * 16), src, valid);
        used_async = 1;
        return;
    }

    const uint64_t uk_end = reinterpret_cast<uint64_t>(uk_ptr + static_cast<int64_t>(T) * token_rank_k);

    if (rem_r <= 8) {
        if (ch == 0) {
            uint4 out = make_uint4(0, 0, 0, 0);
            if (t_abs < T) {
                const uint16_t* rp = uk_ptr + static_cast<int64_t>(t_abs) * token_rank_k + r0;
                uint64_t row_addr = reinterpret_cast<uint64_t>(rp);
                uint64_t base = row_addr & ~15ULL;
                int rem = static_cast<int>(row_addr & 15ULL);
                uint64_t need = rem ? 32ULL : 16ULL;
                if (base + need <= uk_end) {
                    uint4 v0 = *reinterpret_cast<const uint4*>(base);
                    uint4 vn = rem ? *reinterpret_cast<const uint4*>(base + 16) : make_uint4(0, 0, 0, 0);
                    out = mask_tail_u4(extract_u4_even(v0, vn, rem), 0, rem_r);
                } else {
                    out = load_u4_scalar_u16(rp, 0, rem_r);
                }
            }
            *reinterpret_cast<uint4*>(uk_smem + row * 64 + sch * 16) = out;
        } else if (ch == 1) {
            *reinterpret_cast<uint4*>(uk_smem + row * 64 + sch * 16) = make_uint4(0, 0, 0, 0);
        }
        return;
    }

    const int n_ch_need = (rem_r <= 16) ? 2 : 4;
    const uint16_t* rp = (t_abs < T) ? (uk_ptr + static_cast<int64_t>(t_abs) * token_rank_k + r0) : uk_ptr;
    uint64_t row_addr = reinterpret_cast<uint64_t>(rp);
    uint64_t base = row_addr & ~15ULL;
    int rem = static_cast<int>(row_addr & 15ULL);
    uint64_t need = static_cast<uint64_t>(n_ch_need + (rem ? 1 : 0)) * 16ULL;
    int can_vec = (t_abs < T && (base + need <= uk_end)) ? 1 : 0;

    uint4 v0 = make_uint4(0, 0, 0, 0);
    uint4 v1 = make_uint4(0, 0, 0, 0);
    if (can_vec) {
        if (ch < n_ch_need) {
            v0 = *reinterpret_cast<const uint4*>(base + ch * 16);
        }
        if (rem && ch == n_ch_need - 1) {
            v1 = *reinterpret_cast<const uint4*>(base + n_ch_need * 16);
        }
    }
    uint4 vn;
    vn.x = __shfl_down_sync(0xffffffffu, v0.x, 1, 4);
    vn.y = __shfl_down_sync(0xffffffffu, v0.y, 1, 4);
    vn.z = __shfl_down_sync(0xffffffffu, v0.z, 1, 4);
    vn.w = __shfl_down_sync(0xffffffffu, v0.w, 1, 4);
    if (ch == n_ch_need - 1) {
        vn = v1;
    }

    if (ch < n_ch_need) {
        uint4 out = make_uint4(0, 0, 0, 0);
        if (can_vec) {
            out = extract_u4_even(v0, vn, rem);
            if (rem_r < 32) {
                out = mask_tail_u4(out, ch * 8, rem_r);
            }
        } else if (t_abs < T) {
            out = load_u4_scalar_u16(rp, ch * 8, rem_r);
        }
        *reinterpret_cast<uint4*>(uk_smem + row * 64 + sch * 16) = out;
    }
}

static __device__ __forceinline__ void mma_uk_mk_step(
    float k_lo[4][4], float k_hi[4][4],
    const uint8_t* uk_smem, const uint8_t* mk_cur,
    int warp_m, int warp_n, int lane, int sub, int ks_end
) {
    for (int ks = 0; ks < ks_end; ++ks) {
        int a_row = warp_m * 16 + (sub & 1) * 8 + (lane & 7);
        int a_ch = ks * 2 + (sub >> 1);
        int a_sch = a_ch ^ ((a_row >> 1) & 3);
        uint32_t a0, a1, a2, a3;
        ldmatrix_x4(a0, a1, a2, a3, smem_u32(uk_smem + a_row * 64 + a_sch * 16));

        int b_k = ks * 16 + (sub & 1) * 8 + (lane & 7);
        #pragma unroll
        for (int j2 = 0; j2 < 4; j2 += 2) {
            int n_ch_lo = (warp_n * 4) + j2 + (sub >> 1);
            int n_ch_hi = 8 + (warp_n * 4) + j2 + (sub >> 1);
            uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
            ldmatrix_x4_trans(b0, b1, b2, b3, smem_u32(mk_cur + b_k * 256 + (n_ch_lo ^ (b_k & 7)) * 16));
            ldmatrix_x4_trans(b4, b5, b6, b7, smem_u32(mk_cur + b_k * 256 + (n_ch_hi ^ (b_k & 7)) * 16));
            mma_bf16_m16n8k16(k_lo[j2][0], k_lo[j2][1], k_lo[j2][2], k_lo[j2][3], a0, a1, a2, a3, b0, b1);
            mma_bf16_m16n8k16(k_lo[j2 + 1][0], k_lo[j2 + 1][1], k_lo[j2 + 1][2], k_lo[j2 + 1][3], a0, a1, a2, a3, b2, b3);
            mma_bf16_m16n8k16(k_hi[j2][0], k_hi[j2][1], k_hi[j2][2], k_hi[j2][3], a0, a1, a2, a3, b4, b5);
            mma_bf16_m16n8k16(k_hi[j2 + 1][0], k_hi[j2 + 1][1], k_hi[j2 + 1][2], k_hi[j2 + 1][3], a0, a1, a2, a3, b6, b7);
        }
    }
}

static __device__ __forceinline__ void issue_uk_raw(
    uint8_t* raw, const uint16_t* uk_ptr, int tid, int t0, int T, int r0, int token_rank_k
) {
    const uint64_t uk_end = reinterpret_cast<uint64_t>(uk_ptr) + static_cast<uint64_t>(T) * token_rank_k * 2ULL;
    for (int i = tid; i < 320; i += 256) {
        const int row = i / 5;
        const int k = i - row * 5;
        const int t_abs = t0 + row;
        int nb = 0;
        uint64_t src = reinterpret_cast<uint64_t>(uk_ptr);
        if (t_abs < T) {
            uint64_t a = reinterpret_cast<uint64_t>(uk_ptr + static_cast<int64_t>(t_abs) * token_rank_k + r0);
            src = (a & ~15ULL) + static_cast<uint64_t>(k) * 16ULL;
            if (src < uk_end) {
                uint64_t left = uk_end - src;
                nb = left >= 16ULL ? 16 : static_cast<int>(left);
            } else {
                src = reinterpret_cast<uint64_t>(uk_ptr);
            }
        }
        cp_async16_n(smem_u32(raw + row * 80 + k * 16), reinterpret_cast<const void*>(src), nb);
    }
}

static __device__ __forceinline__ uint32_t raw_pair(const uint8_t* rowp, int o, int col, int lim) {
    const int ob = o & ~3;
    const uint32_t w0 = *reinterpret_cast<const uint32_t*>(rowp + ob);
    const uint32_t w1 = *reinterpret_cast<const uint32_t*>(rowp + ob + 4);
    uint32_t v = __byte_perm(w0, w1, (o & 2) ? 0x5432 : 0x3210);
    if (col + 2 > lim) {
        v = (col + 1 == lim) ? (v & 0x0000FFFFu) : 0u;
    }
    return v;
}

static __device__ __forceinline__ void mma_ukraw_mk_step(
    float k_lo[4][4], float k_hi[4][4],
    const uint8_t* raw, const uint8_t* mk_cur,
    int warp_m, int warp_n, int lane, int sub, int ks_end,
    int rem_a, int rem_b, int lim
) {
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const uint8_t* ra = raw + (warp_m * 16 + g) * 80;
    const uint8_t* rb = ra + 8 * 80;
    for (int ks = 0; ks < ks_end; ++ks) {
        const int c0 = ks * 16 + 2 * t4;
        const int c1 = c0 + 8;
        const uint32_t a0 = raw_pair(ra, rem_a + 2 * c0, c0, lim);
        const uint32_t a1 = raw_pair(rb, rem_b + 2 * c0, c0, lim);
        const uint32_t a2 = raw_pair(ra, rem_a + 2 * c1, c1, lim);
        const uint32_t a3 = raw_pair(rb, rem_b + 2 * c1, c1, lim);
        int b_k = ks * 16 + (sub & 1) * 8 + (lane & 7);
        #pragma unroll
        for (int j2 = 0; j2 < 4; j2 += 2) {
            int n_ch_lo = (warp_n * 4) + j2 + (sub >> 1);
            int n_ch_hi = 8 + (warp_n * 4) + j2 + (sub >> 1);
            uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
            ldmatrix_x4_trans(b0, b1, b2, b3, smem_u32(mk_cur + b_k * 256 + (n_ch_lo ^ (b_k & 7)) * 16));
            ldmatrix_x4_trans(b4, b5, b6, b7, smem_u32(mk_cur + b_k * 256 + (n_ch_hi ^ (b_k & 7)) * 16));
            mma_bf16_m16n8k16(k_lo[j2][0], k_lo[j2][1], k_lo[j2][2], k_lo[j2][3], a0, a1, a2, a3, b0, b1);
            mma_bf16_m16n8k16(k_lo[j2 + 1][0], k_lo[j2 + 1][1], k_lo[j2 + 1][2], k_lo[j2 + 1][3], a0, a1, a2, a3, b2, b3);
            mma_bf16_m16n8k16(k_hi[j2][0], k_hi[j2][1], k_hi[j2][2], k_hi[j2][3], a0, a1, a2, a3, b4, b5);
            mma_bf16_m16n8k16(k_hi[j2 + 1][0], k_hi[j2 + 1][1], k_hi[j2 + 1][2], k_hi[j2 + 1][3], a0, a1, a2, a3, b6, b7);
        }
    }
}

struct KDesc {
    uint64_t q_ptr;
    uint64_t uk_ptr;
    uint64_t mk_ptr;
    uint64_t packed_k_ptr;
    uint64_t scale_k_ptr;
    uint64_t cos_ptr;
    uint64_t sin_ptr;
    int32_t T;
    int32_t token_rank_k;
    int32_t slot;
    int32_t query_position;
    int32_t blocks_per_split;
    int32_t out_seq_idx;
};

template <int BITS_K, int ROT_MODE, int N_REP>
static __device__ __forceinline__ void sm80_k_scores_body(
    const KDesc* __restrict__ descs,
    const void* __restrict__ rot0_ptr,
    const void* __restrict__ rot1_ptr,
    const void* __restrict__ rot2_ptr,
    float* __restrict__ logits_ptr,
    int n_kv,
    int batch,
    int max_T,
    float sm_scale,
    float s1,
    float s2,
    float s3,
    float inv_rot_scale,
    int causal,
    int cos_sym,
    int q_is_bf16,
    int cos_is_bf16
) {
    constexpr int BLOCK_T = 64;
    constexpr int D = 128;
    constexpr int HALF = 64;
    constexpr int IS_INT8 = (ROT_MODE == 0 || ROT_MODE == 1 || ROT_MODE == 4) ? 1 : 0;
    constexpr int N_INT8_PIECES = (ROT_MODE == 0) ? 3 : ((ROT_MODE == 1) ? 2 : ((ROT_MODE == 4) ? 1 : 0));
    constexpr int N_FP16_PIECES = (ROT_MODE == 2) ? 2 : ((ROT_MODE == 3) ? 1 : 0);
    constexpr int ROT_BYTES = (BITS_K == 0) ? 0 : (IS_INT8 ? (N_INT8_PIECES * 16384) : (N_FP16_PIECES * 32768));
    constexpr int PIN_MK_ROWS = (BITS_K == 0)
        ? ((N_REP <= 5) ? 256 : 192)
        : ((IS_INT8 && (N_INT8_PIECES <= 2 || N_REP <= 5)) ? 64 : ((ROT_MODE == 3) ? 64 : 0));
    constexpr int PIN_MK_BYTES = PIN_MK_ROWS * 256;

    int total_w = 0;
    for (int b = 0; b < batch; ++b) {
        total_w += (descs[b].T + BLOCK_T - 1) / BLOCK_T;
    }
    const int cph = max(1, static_cast<int>(gridDim.x) / n_kv);
    const int h_fix = blockIdx.x % n_kv;
    const int jc = blockIdx.x / n_kv;
    if (jc >= cph) {
        return;
    }
    const int base_t = total_w / cph;
    const int rem_t = total_w % cph;
    const int tile_lo = jc * base_t + min(jc, rem_t);
    const int tile_hi = tile_lo + base_t + ((jc < rem_t) ? 1 : 0);
    if (tile_lo >= tile_hi) {
        return;
    }

    extern __shared__ __align__(16) uint8_t smem_raw[];
    uint8_t* rot_smem = smem_raw;
    uint8_t* pin_mk_smem = rot_smem + ROT_BYTES;
    uint8_t* stage_smem = pin_mk_smem + PIN_MK_BYTES;
    float* q_smem = reinterpret_cast<float*>(stage_smem + 12288);
    float* score_smem = q_smem + N_REP * D;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int row0 = warp_m * 16 + g;
    const int row1 = row0 + 8;
    const int sub = lane >> 3;
    const float ninf = neg_inf_f32();

    if constexpr (BITS_K > 0) {
        if constexpr (IS_INT8) {
            const void* rptrs[3] = {rot0_ptr, rot1_ptr, rot2_ptr};
            for (int p = 0; p < N_INT8_PIECES; ++p) {
                const uint8_t* src_p = reinterpret_cast<const uint8_t*>(rptrs[p]);
                uint8_t* dst_p = rot_smem + p * 16384;
                for (int i = tid; i < 1024; i += 256) {
                    int n = i >> 3;
                    int ch = i & 7;
                    int sch = ch ^ (n & 7);
                    cp_async16_z(smem_u32(dst_p + n * 128 + sch * 16), src_p + n * 128 + ch * 16, 1);
                }
            }
        } else {
            const void* rptrs[2] = {rot0_ptr, rot1_ptr};
            for (int p = 0; p < N_FP16_PIECES; ++p) {
                const uint8_t* src_p = reinterpret_cast<const uint8_t*>(rptrs[p]);
                uint8_t* dst_p = rot_smem + p * 32768;
                for (int i = tid; i < 2048; i += 256) {
                    int n = i >> 4;
                    int ch = i & 15;
                    int sch = ch ^ (n & 7);
                    cp_async16_z(smem_u32(dst_p + n * 256 + sch * 16), src_p + n * 256 + ch * 16, 1);
                }
            }
        }
        cp_async_commit();
        cp_async_wait_all();
        __syncthreads();
    }

    int cur_b = -1;
    int cur_h = -1;
    KDesc dsc;
    const void* q_ptr = nullptr;
    const uint16_t* uk_ptr = nullptr;
    const uint16_t* mk_ptr = nullptr;
    const uint8_t* packed_k_ptr = nullptr;
    const float* scale_k_ptr = nullptr;
    const void* cos_ptr = nullptr;
    const void* sin_ptr = nullptr;
    int T = 0;
    int token_rank_k = 0;
    int query_position = 0;
    int out_seq_idx = 0;
    int64_t mk_base = 0;
    constexpr int CAN_OV8 = (BITS_K == 8 && IS_INT8 && PIN_MK_ROWS > 0) ? 1 : 0;
    constexpr int CAN_OV_SUB = ((BITS_K == 4 || BITS_K == 2) && IS_INT8 && PIN_MK_ROWS > 0) ? 1 : 0;
    int can_overlap_codes8 = 0;
    int can_overlap_sub = 0;
    int use_double_uk = 0;
    int use_stream = 0;

    int pid_b = 0;
    int blk = tile_lo;
    int nb_cur = (descs[0].T + BLOCK_T - 1) / BLOCK_T;
    while (blk >= nb_cur) {
        blk -= nb_cur;
        ++pid_b;
        nb_cur = (descs[pid_b].T + BLOCK_T - 1) / BLOCK_T;
    }
    const int pid_h = h_fix;
    for (int tile = tile_lo; tile < tile_hi; ++tile) {
        if (tile > tile_lo) {
            ++blk;
            while (blk >= nb_cur) {
                blk -= nb_cur;
                ++pid_b;
                nb_cur = (descs[pid_b].T + BLOCK_T - 1) / BLOCK_T;
            }
        }

        if (pid_b != cur_b || pid_h != cur_h) {
            if (cur_b != -1) {
                __syncthreads();
            }
            cur_b = pid_b;
            cur_h = pid_h;
            dsc = descs[pid_b];
            q_ptr = reinterpret_cast<const void*>(dsc.q_ptr);
            uk_ptr = reinterpret_cast<const uint16_t*>(dsc.uk_ptr);
            mk_ptr = reinterpret_cast<const uint16_t*>(dsc.mk_ptr);
            packed_k_ptr = reinterpret_cast<const uint8_t*>(dsc.packed_k_ptr);
            scale_k_ptr = reinterpret_cast<const float*>(dsc.scale_k_ptr);
            cos_ptr = reinterpret_cast<const void*>(dsc.cos_ptr);
            sin_ptr = reinterpret_cast<const void*>(dsc.sin_ptr);
            T = dsc.T;
            token_rank_k = dsc.token_rank_k;
            query_position = dsc.query_position;
            out_seq_idx = dsc.out_seq_idx;
            mk_base = (static_cast<int64_t>(dsc.slot) * n_kv + pid_h) * token_rank_k * D;
            can_overlap_codes8 = (CAN_OV8 && token_rank_k <= PIN_MK_ROWS) ? 1 : 0;
            can_overlap_sub = (CAN_OV_SUB && token_rank_k <= PIN_MK_ROWS) ? 1 : 0;
            use_double_uk = (PIN_MK_ROWS > 0 && token_rank_k <= PIN_MK_ROWS && !can_overlap_codes8) ? 1 : 0;
            use_stream = (PIN_MK_ROWS >= 64 && token_rank_k > PIN_MK_ROWS) ? 1 : 0;

            for (int idx = tid; idx < N_REP * D; idx += 256) {
                int r = idx / D;
                int col = idx % D;
                q_smem[idx] = load_scalar_f32(q_ptr, (pid_h * N_REP + r) * D + col, q_is_bf16);
            }
            if constexpr (PIN_MK_ROWS > 0) {
                const int pin_rows = use_stream ? (PIN_MK_ROWS - 64) : min(token_rank_k, PIN_MK_ROWS);
                const int pin_padded = (pin_rows + 31) & ~31;
                const int total_ch = pin_padded * 16;
                for (int i = tid; i < total_ch; i += 256) {
                    int r = i >> 4;
                    int ch = i & 15;
                    int sch = ch ^ (r & 7);
                    int valid = (r < pin_rows) ? 1 : 0;
                    int r_cl = valid ? r : 0;
                    const uint8_t* src = reinterpret_cast<const uint8_t*>(mk_ptr + mk_base + static_cast<int64_t>(r_cl) * D) + ch * 16;
                    cp_async16_z(smem_u32(pin_mk_smem + r * 256 + sch * 16), src, valid);
                }
                if (total_ch > 0) {
                    cp_async_commit();
                    cp_async_wait_all();
                }
            }
            __syncthreads();
        }

        const int t0 = blk * BLOCK_T;
        if (causal && t0 > query_position) {
            for (int idx = tid; idx < N_REP * BLOCK_T; idx += 256) {
                int r = idx / BLOCK_T;
                int tl_i = idx % BLOCK_T;
                int t_abs = t0 + tl_i;
                if (t_abs < T) {
                    int64_t lrow = (static_cast<int64_t>(out_seq_idx) * n_kv + pid_h) * N_REP + r;
                    logits_ptr[lrow * max_T + t_abs] = ninf;
                }
            }
            continue;
        }

        uint8_t* uk_smem = stage_smem;
        uint8_t* mk_stage_smem = stage_smem + 4096;
        uint8_t* pk4_smem = stage_smem + 8192;

        float k_lo[4][4];
        float k_hi[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                k_lo[j][c] = 0.0f;
                k_hi[j][c] = 0.0f;
            }
        }

        int codes_pref = 0;
        uint8_t* a_pref = stage_smem;
        if (use_stream) {
            if constexpr (PIN_MK_ROWS >= 64) {
                uint8_t* sreg = pin_mk_smem + (PIN_MK_ROWS - 64) * 256;
                const int pin_rows_s = PIN_MK_ROWS - 64;
                const int nch = (token_rank_k + 31) >> 5;
                const uint32_t uk_lo = static_cast<uint32_t>(reinterpret_cast<uint64_t>(uk_ptr));
                const int rem_a = static_cast<int>((uk_lo + static_cast<uint32_t>(t0 + warp_m * 16 + g) * static_cast<uint32_t>(token_rank_k) * 2u) & 15u);
                const int rem_b = static_cast<int>((uk_lo + static_cast<uint32_t>(t0 + warp_m * 16 + g + 8) * static_cast<uint32_t>(token_rank_k) * 2u) & 15u);
                auto issue_chunk = [&](int c) {
                    uint8_t* base = sreg + (c & 1) * 13312;
                    const int r0c = c * 32;
                    if (r0c >= pin_rows_s) {
                        for (int i = tid; i < 512; i += 256) {
                            int r = i >> 4;
                            int ch = i & 15;
                            int sch = ch ^ (r & 7);
                            int r_abs = r0c + r;
                            int valid = (r_abs < token_rank_k) ? 1 : 0;
                            int r_cl = valid ? r_abs : 0;
                            const uint8_t* src = reinterpret_cast<const uint8_t*>(mk_ptr + mk_base + static_cast<int64_t>(r_cl) * D) + ch * 16;
                            cp_async16_z(smem_u32(base + 5120 + r * 256 + sch * 16), src, valid);
                        }
                    }
                    issue_uk_raw(base, uk_ptr, tid, t0, T, r0c, token_rank_k);
                    cp_async_commit();
                };
                issue_chunk(0);
                for (int c = 0; c < nch; ++c) {
                    if (c + 1 < nch) {
                        issue_chunk(c + 1);
                    } else {
                        if constexpr (IS_INT8 && BITS_K > 0) {
                            uint8_t* cb = sreg + ((c + 1) & 1) * 13312;
                            if constexpr (BITS_K == 8) {
                                for (int i = tid; i < 512; i += 256) {
                                    int row = i >> 3;
                                    int ch = i & 7;
                                    int sch = ch ^ (row & 7);
                                    int t_abs = t0 + row;
                                    int valid = (t_abs < T) ? 1 : 0;
                                    int t_cl = valid ? t_abs : 0;
                                    const uint8_t* src = packed_k_ptr + (static_cast<int64_t>(pid_h) * T + t_cl) * D + ch * 16;
                                    cp_async16_z(smem_u32(cb + row * 128 + sch * 16), src, valid);
                                }
                            } else if constexpr (BITS_K == 4) {
                                int row = tid >> 2;
                                int ch4 = tid & 3;
                                int t_abs = t0 + row;
                                int valid = (t_abs < T) ? 1 : 0;
                                int t_cl = valid ? t_abs : 0;
                                const uint8_t* src = packed_k_ptr + (static_cast<int64_t>(pid_h) * T + t_cl) * 64 + ch4 * 16;
                                cp_async16_z(smem_u32(cb + 8192 + tid * 16), src, valid);
                            } else {
                                if (tid < 128) {
                                    int row = tid >> 1;
                                    int ch2 = tid & 1;
                                    int t_abs = t0 + row;
                                    int valid = (t_abs < T) ? 1 : 0;
                                    int t_cl = valid ? t_abs : 0;
                                    const uint8_t* src = packed_k_ptr + (static_cast<int64_t>(pid_h) * T + t_cl) * 32 + ch2 * 16;
                                    cp_async16_z(smem_u32(cb + 8192 + tid * 16), src, valid);
                                }
                            }
                            a_pref = cb;
                            codes_pref = 1;
                        }
                        cp_async_commit();
                    }
                    cp_async_wait_group1();
                    __syncthreads();
                    const uint8_t* cbase = sreg + (c & 1) * 13312;
                    const int r0c = c * 32;
                    const uint8_t* mk_cur = (r0c < pin_rows_s) ? (pin_mk_smem + r0c * 256) : (cbase + 5120);
                    const int ks_end = (r0c + 16 < token_rank_k) ? 2 : 1;
                    mma_ukraw_mk_step(k_lo, k_hi, cbase, mk_cur, warp_m, warp_n, lane, sub, ks_end,
                                      (rem_a + 64 * c) & 15, (rem_b + 64 * c) & 15, token_rank_k - r0c);
                    __syncthreads();
                }
                cp_async_wait_all();
                __syncthreads();
            }
        } else if (use_double_uk) {
            if constexpr (PIN_MK_ROWS > 0 && !CAN_OV8) {
                uint8_t* uk_buf[2] = {stage_smem, stage_smem + 4096};
                int uk0_async = 0;
                if (token_rank_k > 0) {
                    load_uk_tile(uk_buf[0], uk_ptr, tid, t0, T, 0, token_rank_k, uk0_async);
                    if (uk0_async) {
                        cp_async_commit();
                    }
                }
                if constexpr (CAN_OV_SUB) {
                    if constexpr (BITS_K == 4) {
                        int row = tid >> 2;
                        int ch4 = tid & 3;
                        int t_abs = t0 + row;
                        int valid = (t_abs < T) ? 1 : 0;
                        int t_cl = valid ? t_abs : 0;
                        const uint8_t* src = packed_k_ptr + (static_cast<int64_t>(pid_h) * T + t_cl) * 64 + ch4 * 16;
                        cp_async16_z(smem_u32(pk4_smem + tid * 16), src, valid);
                    } else {
                        if (tid < 128) {
                            int row = tid >> 1;
                            int ch2 = tid & 1;
                            int t_abs = t0 + row;
                            int valid = (t_abs < T) ? 1 : 0;
                            int t_cl = valid ? t_abs : 0;
                            const uint8_t* src = packed_k_ptr + (static_cast<int64_t>(pid_h) * T + t_cl) * 32 + ch2 * 16;
                            cp_async16_z(smem_u32(pk4_smem + tid * 16), src, valid);
                        }
                    }
                    cp_async_commit();
                }
                if (token_rank_k > 0) {
                    if (uk0_async) {
                        if constexpr (CAN_OV_SUB) {
                            cp_async_wait_group1();
                        } else {
                            cp_async_wait_all();
                        }
                    }
                    __syncthreads();

                    for (int r0 = 0; r0 < token_rank_k; r0 += 32) {
                        int buf = (r0 >> 5) & 1;
                        int next = buf ^ 1;
                        int has_next = (r0 + 32 < token_rank_k) ? 1 : 0;
                        int next_async = 0;
                        if (has_next) {
                            load_uk_tile(uk_buf[next], uk_ptr, tid, t0, T, r0 + 32, token_rank_k, next_async);
                            if (next_async) {
                                cp_async_commit();
                            }
                        }
                        int ks_end = (r0 + 16 < token_rank_k) ? 2 : 1;
                        mma_uk_mk_step(k_lo, k_hi, uk_buf[buf], pin_mk_smem + r0 * 256, warp_m, warp_n, lane, sub, ks_end);
                        if (has_next) {
                            if (next_async) {
                                cp_async_wait_all();
                            }
                            __syncthreads();
                        }
                    }
                    if constexpr (BITS_K > 0) {
                        if constexpr (CAN_OV_SUB) {
                            cp_async_wait_all();
                        }
                        __syncthreads();
                    }
                } else if constexpr (CAN_OV_SUB) {
                    cp_async_wait_all();
                    __syncthreads();
                }
            }
        } else {
            if constexpr (CAN_OV8) {
                if (can_overlap_codes8) {
                    int uk0_async = 0;
                    if (token_rank_k > 0) {
                        load_uk_tile(uk_smem, uk_ptr, tid, t0, T, 0, token_rank_k, uk0_async);
                        if (uk0_async) {
                            cp_async_commit();
                        }
                    }
                    for (int i = tid; i < 512; i += 256) {
                        int row = i >> 3;
                        int ch = i & 7;
                        int sch = ch ^ (row & 7);
                        int t_abs = t0 + row;
                        int valid = (t_abs < T) ? 1 : 0;
                        int t_cl = valid ? t_abs : 0;
                        const uint8_t* src = packed_k_ptr + (static_cast<int64_t>(pid_h) * T + t_cl) * D + ch * 16;
                        cp_async16_z(smem_u32(mk_stage_smem + row * 128 + sch * 16), src, valid);
                    }
                    cp_async_commit();
                    if (token_rank_k > 0) {
                        if (uk0_async) {
                            cp_async_wait_group1();
                        }
                        __syncthreads();
                        int ks_end0 = (16 < token_rank_k) ? 2 : 1;
                        mma_uk_mk_step(k_lo, k_hi, uk_smem, pin_mk_smem, warp_m, warp_n, lane, sub, ks_end0);
                        for (int r0 = 32; r0 < token_rank_k; r0 += 32) {
                            __syncthreads();
                            int step_async = 0;
                            load_uk_tile(uk_smem, uk_ptr, tid, t0, T, r0, token_rank_k, step_async);
                            if (step_async) {
                                cp_async_commit();
                                cp_async_wait_all();
                            }
                            __syncthreads();
                            int ks_end = (r0 + 16 < token_rank_k) ? 2 : 1;
                            mma_uk_mk_step(k_lo, k_hi, uk_smem, pin_mk_smem + r0 * 256, warp_m, warp_n, lane, sub, ks_end);
                        }
                    }
                }
            }
            if (!can_overlap_codes8) {
                for (int r0 = 0; r0 < token_rank_k; r0 += 32) {
                    const int use_pinned = (PIN_MK_ROWS > 0 && r0 < PIN_MK_ROWS) ? 1 : 0;
                    int step_async = 0;
                    if (!use_pinned) {
                        for (int i = tid; i < 512; i += 256) {
                            int r = i >> 4;
                            int ch = i & 15;
                            int sch = ch ^ (r & 7);
                            int r_abs = r0 + r;
                            int valid = (r_abs < token_rank_k) ? 1 : 0;
                            int r_cl = valid ? r_abs : 0;
                            const uint8_t* src = reinterpret_cast<const uint8_t*>(mk_ptr + mk_base + static_cast<int64_t>(r_cl) * D) + ch * 16;
                            cp_async16_z(smem_u32(mk_stage_smem + r * 256 + sch * 16), src, valid);
                        }
                        step_async = 1;
                    }
                    load_uk_tile(uk_smem, uk_ptr, tid, t0, T, r0, token_rank_k, step_async);
                    if (step_async) {
                        cp_async_commit();
                        cp_async_wait_all();
                    }
                    __syncthreads();
                    const uint8_t* mk_cur = use_pinned ? (pin_mk_smem + r0 * 256) : mk_stage_smem;
                    const int ks_end = (r0 + 16 < token_rank_k) ? 2 : 1;
                    mma_uk_mk_step(k_lo, k_hi, uk_smem, mk_cur, warp_m, warp_n, lane, sub, ks_end);
                    __syncthreads();
                }
            }
        }

        if constexpr (BITS_K > 0) {
            const float s_row0 = (t0 + row0 < T) ? scale_k_ptr[static_cast<int64_t>(pid_h) * T + t0 + row0] : 0.0f;
            const float s_row1 = (t0 + row1 < T) ? scale_k_ptr[static_cast<int64_t>(pid_h) * T + t0 + row1] : 0.0f;

            if constexpr (IS_INT8) {
                uint8_t* a_smem = codes_pref ? a_pref : (can_overlap_codes8 ? mk_stage_smem : stage_smem);
                if constexpr (BITS_K == 8) {
                    if (codes_pref) {
                    } else if (can_overlap_codes8) {
                        cp_async_wait_all();
                    } else {
                        for (int i = tid; i < 512; i += 256) {
                            int row = i >> 3;
                            int ch = i & 7;
                            int sch = ch ^ (row & 7);
                            int t_abs = t0 + row;
                            int valid = (t_abs < T) ? 1 : 0;
                            int t_cl = valid ? t_abs : 0;
                            const uint8_t* src = packed_k_ptr + (static_cast<int64_t>(pid_h) * T + t_cl) * D + ch * 16;
                            cp_async16_z(smem_u32(a_smem + row * 128 + sch * 16), src, valid);
                        }
                        cp_async_commit();
                        cp_async_wait_all();
                    }
                } else if constexpr (BITS_K == 4) {
                    int row = tid >> 2;
                    int ch4 = tid & 3;
                    int t_abs = t0 + row;
                    uint4 ev = make_uint4(0, 0, 0, 0);
                    uint4 od = make_uint4(0, 0, 0, 0);
                    if (t_abs < T) {
                        uint4 pk = codes_pref
                            ? *reinterpret_cast<const uint4*>(a_pref + 8192 + tid * 16)
                            : can_overlap_sub
                            ? *reinterpret_cast<const uint4*>(pk4_smem + tid * 16)
                            : *reinterpret_cast<const uint4*>(packed_k_ptr + (static_cast<int64_t>(pid_h) * T + t_abs) * 64 + ch4 * 16);
                        ev.x = ((pk.x & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
                        ev.y = ((pk.y & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
                        ev.z = ((pk.z & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
                        ev.w = ((pk.w & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
                        od.x = (((pk.x >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
                        od.y = (((pk.y >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
                        od.z = (((pk.z >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
                        od.w = (((pk.w >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
                    }
                    int sch_e = ch4 ^ (row & 7);
                    int sch_o = (4 + ch4) ^ (row & 7);
                    *reinterpret_cast<uint4*>(a_smem + row * 128 + sch_e * 16) = ev;
                    *reinterpret_cast<uint4*>(a_smem + row * 128 + sch_o * 16) = od;
                } else {
                    if (tid < 128) {
                        int row = tid >> 1;
                        int ch2 = tid & 1;
                        int t_abs = t0 + row;
                        uint4 c0 = make_uint4(0, 0, 0, 0);
                        uint4 c1 = make_uint4(0, 0, 0, 0);
                        uint4 c2 = make_uint4(0, 0, 0, 0);
                        uint4 c3 = make_uint4(0, 0, 0, 0);
                        if (t_abs < T) {
                            uint4 pk = codes_pref
                                ? *reinterpret_cast<const uint4*>(a_pref + 8192 + tid * 16)
                                : can_overlap_sub
                                ? *reinterpret_cast<const uint4*>(pk4_smem + tid * 16)
                                : *reinterpret_cast<const uint4*>(packed_k_ptr + (static_cast<int64_t>(pid_h) * T + t_abs) * 32 + ch2 * 16);
                            c0.x = ((pk.x & 0x03030303u) + 0x7E7E7E7Eu) ^ 0x80808080u;
                            c0.y = ((pk.y & 0x03030303u) + 0x7E7E7E7Eu) ^ 0x80808080u;
                            c0.z = ((pk.z & 0x03030303u) + 0x7E7E7E7Eu) ^ 0x80808080u;
                            c0.w = ((pk.w & 0x03030303u) + 0x7E7E7E7Eu) ^ 0x80808080u;
                            c1.x = (((pk.x >> 2) & 0x03030303u) + 0x7E7E7E7Eu) ^ 0x80808080u;
                            c1.y = (((pk.y >> 2) & 0x03030303u) + 0x7E7E7E7Eu) ^ 0x80808080u;
                            c1.z = (((pk.z >> 2) & 0x03030303u) + 0x7E7E7E7Eu) ^ 0x80808080u;
                            c1.w = (((pk.w >> 2) & 0x03030303u) + 0x7E7E7E7Eu) ^ 0x80808080u;
                            c2.x = (((pk.x >> 4) & 0x03030303u) + 0x7E7E7E7Eu) ^ 0x80808080u;
                            c2.y = (((pk.y >> 4) & 0x03030303u) + 0x7E7E7E7Eu) ^ 0x80808080u;
                            c2.z = (((pk.z >> 4) & 0x03030303u) + 0x7E7E7E7Eu) ^ 0x80808080u;
                            c2.w = (((pk.w >> 4) & 0x03030303u) + 0x7E7E7E7Eu) ^ 0x80808080u;
                            c3.x = (((pk.x >> 6) & 0x03030303u) + 0x7E7E7E7Eu) ^ 0x80808080u;
                            c3.y = (((pk.y >> 6) & 0x03030303u) + 0x7E7E7E7Eu) ^ 0x80808080u;
                            c3.z = (((pk.z >> 6) & 0x03030303u) + 0x7E7E7E7Eu) ^ 0x80808080u;
                            c3.w = (((pk.w >> 6) & 0x03030303u) + 0x7E7E7E7Eu) ^ 0x80808080u;
                        }
                        *reinterpret_cast<uint4*>(a_smem + row * 128 + ((0 + ch2) ^ (row & 7)) * 16) = c0;
                        *reinterpret_cast<uint4*>(a_smem + row * 128 + ((2 + ch2) ^ (row & 7)) * 16) = c1;
                        *reinterpret_cast<uint4*>(a_smem + row * 128 + ((4 + ch2) ^ (row & 7)) * 16) = c2;
                        *reinterpret_cast<uint4*>(a_smem + row * 128 + ((6 + ch2) ^ (row & 7)) * 16) = c3;
                    }
                }
                __syncthreads();

                const float sp[3] = {s1, s2, s3};
                uint32_t af[4][4];
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    int a_row = warp_m * 16 + (sub & 1) * 8 + (lane & 7);
                    int a_ch = ks * 2 + (sub >> 1);
                    int a_sch = a_ch ^ (a_row & 7);
                    ldmatrix_x4(af[ks][0], af[ks][1], af[ks][2], af[ks][3], smem_u32(a_smem + a_row * 128 + a_sch * 16));
                }
                #pragma unroll 1
                for (int h_idx = 0; h_idx < 2; ++h_idx) {
                    #pragma unroll 1
                    for (int piece = N_INT8_PIECES - 1; piece >= 0; --piece) {
                        int32_t acc[4][4];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            #pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                acc[j][c] = 0x4B400000;
                            }
                        }
                        const uint8_t* qt = rot_smem + piece * 16384;
                        #pragma unroll
                        for (int ks = 0; ks < 4; ++ks) {
                            const uint32_t a0 = af[ks][0];
                            const uint32_t a1 = af[ks][1];
                            const uint32_t a2 = af[ks][2];
                            const uint32_t a3 = af[ks][3];

                            int n_base0 = h_idx * 64 + warp_n * 32;
                            int b_n0 = n_base0 + (sub >> 1) * 8 + (lane & 7);
                            int b_n1 = n_base0 + 16 + (sub >> 1) * 8 + (lane & 7);
                            int b_ch = ks * 2 + (sub & 1);
                            uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
                            ldmatrix_x4(b0, b1, b2, b3, smem_u32(qt + b_n0 * 128 + (b_ch ^ (b_n0 & 7)) * 16));
                            ldmatrix_x4(b4, b5, b6, b7, smem_u32(qt + b_n1 * 128 + (b_ch ^ (b_n1 & 7)) * 16));
                            mma_s8_m16n8k32(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0, b1);
                            mma_s8_m16n8k32(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b2, b3);
                            mma_s8_m16n8k32(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0, a1, a2, a3, b4, b5);
                            mma_s8_m16n8k32(acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0, a1, a2, a3, b6, b7);
                        }
                        float sc0 = sp[piece] * s_row0;
                        float sc1 = sp[piece] * s_row1;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float f0 = __int_as_float(acc[j][0]) - 12582912.0f;
                            const float f1 = __int_as_float(acc[j][1]) - 12582912.0f;
                            const float f2 = __int_as_float(acc[j][2]) - 12582912.0f;
                            const float f3 = __int_as_float(acc[j][3]) - 12582912.0f;
                            if (h_idx == 0) {
                                k_lo[j][0] += f0 * sc0;
                                k_lo[j][1] += f1 * sc0;
                                k_lo[j][2] += f2 * sc1;
                                k_lo[j][3] += f3 * sc1;
                            } else {
                                k_hi[j][0] += f0 * sc0;
                                k_hi[j][1] += f1 * sc0;
                                k_hi[j][2] += f2 * sc1;
                                k_hi[j][3] += f3 * sc1;
                            }
                        }
                    }
                }
            } else {
                uint8_t* a_smem = stage_smem;
                const float se0 = s_row0 * inv_rot_scale;
                const float se1 = s_row1 * inv_rot_scale;
                #pragma unroll 1
                for (int kh = 0; kh < 2; ++kh) {
                    for (int i = tid; i < 512; i += 256) {
                        int row = i >> 3;
                        int ch = i & 7;
                        int sch = ch ^ (row & 7);
                        int t_abs = t0 + row;
                        uint4 out_h = make_uint4(0, 0, 0, 0);
                        if (t_abs < T) {
                            if constexpr (BITS_K == 8) {
                                uint2 raw = *reinterpret_cast<const uint2*>(
                                    packed_k_ptr + (static_cast<int64_t>(pid_h) * T + t_abs) * D + kh * 64 + ch * 8
                                );
                                const int8_t* b = reinterpret_cast<const int8_t*>(&raw);
                                out_h.x = pack_i8x2_to_fp16x2(b[0], b[1]);
                                out_h.y = pack_i8x2_to_fp16x2(b[2], b[3]);
                                out_h.z = pack_i8x2_to_fp16x2(b[4], b[5]);
                                out_h.w = pack_i8x2_to_fp16x2(b[6], b[7]);
                            } else if constexpr (BITS_K == 4) {
                                uint2 raw = *reinterpret_cast<const uint2*>(
                                    packed_k_ptr + (static_cast<int64_t>(pid_h) * T + t_abs) * 64 + ch * 8
                                );
                                uint32_t w0 = (kh == 0) ? (((raw.x & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u)
                                                        : ((((raw.x >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
                                uint32_t w1 = (kh == 0) ? (((raw.y & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u)
                                                        : ((((raw.y >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
                                const int8_t* b0 = reinterpret_cast<const int8_t*>(&w0);
                                const int8_t* b1 = reinterpret_cast<const int8_t*>(&w1);
                                out_h.x = pack_i8x2_to_fp16x2(b0[0], b0[1]);
                                out_h.y = pack_i8x2_to_fp16x2(b0[2], b0[3]);
                                out_h.z = pack_i8x2_to_fp16x2(b1[0], b1[1]);
                                out_h.w = pack_i8x2_to_fp16x2(b1[2], b1[3]);
                            } else {
                                int sub_lane = kh * 2 + (ch >> 2);
                                int byte_off = (ch & 3) * 8;
                                int sh = sub_lane * 2;
                                uint2 raw = *reinterpret_cast<const uint2*>(
                                    packed_k_ptr + (static_cast<int64_t>(pid_h) * T + t_abs) * 32 + byte_off
                                );
                                uint32_t w0 = (((raw.x >> sh) & 0x03030303u) + 0x7E7E7E7Eu) ^ 0x80808080u;
                                uint32_t w1 = (((raw.y >> sh) & 0x03030303u) + 0x7E7E7E7Eu) ^ 0x80808080u;
                                const int8_t* b0 = reinterpret_cast<const int8_t*>(&w0);
                                const int8_t* b1 = reinterpret_cast<const int8_t*>(&w1);
                                out_h.x = pack_i8x2_to_fp16x2(b0[0], b0[1]);
                                out_h.y = pack_i8x2_to_fp16x2(b0[2], b0[3]);
                                out_h.z = pack_i8x2_to_fp16x2(b1[0], b1[1]);
                                out_h.w = pack_i8x2_to_fp16x2(b1[2], b1[3]);
                            }
                        }
                        *reinterpret_cast<uint4*>(a_smem + row * 128 + sch * 16) = out_h;
                    }
                    __syncthreads();

                    #pragma unroll 1
                    for (int h_idx = 0; h_idx < 2; ++h_idx) {
                        float tmp[4][4];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            #pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                tmp[j][c] = 0.0f;
                            }
                        }
                        #pragma unroll 1
                        for (int piece = N_FP16_PIECES - 1; piece >= 0; --piece) {
                            const uint8_t* rt = rot_smem + piece * 32768;
                            #pragma unroll
                            for (int ks = 0; ks < 4; ++ks) {
                                int a_row = warp_m * 16 + (sub & 1) * 8 + (lane & 7);
                                int a_ch = ks * 2 + (sub >> 1);
                                int a_sch = a_ch ^ (a_row & 7);
                                uint32_t a0, a1, a2, a3;
                                ldmatrix_x4(a0, a1, a2, a3, smem_u32(a_smem + a_row * 128 + a_sch * 16));

                                int n_base0 = h_idx * 64 + warp_n * 32;
                                int b_n0 = n_base0 + (sub >> 1) * 8 + (lane & 7);
                                int b_n1 = n_base0 + 16 + (sub >> 1) * 8 + (lane & 7);
                                int b_ch = kh * 8 + ks * 2 + (sub & 1);
                                uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
                                ldmatrix_x4(b0, b1, b2, b3, smem_u32(rt + b_n0 * 256 + (b_ch ^ (b_n0 & 7)) * 16));
                                ldmatrix_x4(b4, b5, b6, b7, smem_u32(rt + b_n1 * 256 + (b_ch ^ (b_n1 & 7)) * 16));
                                mma_fp16_m16n8k16(tmp[0][0], tmp[0][1], tmp[0][2], tmp[0][3], a0, a1, a2, a3, b0, b1);
                                mma_fp16_m16n8k16(tmp[1][0], tmp[1][1], tmp[1][2], tmp[1][3], a0, a1, a2, a3, b2, b3);
                                mma_fp16_m16n8k16(tmp[2][0], tmp[2][1], tmp[2][2], tmp[2][3], a0, a1, a2, a3, b4, b5);
                                mma_fp16_m16n8k16(tmp[3][0], tmp[3][1], tmp[3][2], tmp[3][3], a0, a1, a2, a3, b6, b7);
                            }
                        }
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (h_idx == 0) {
                                k_lo[j][0] += tmp[j][0] * se0;
                                k_lo[j][1] += tmp[j][1] * se0;
                                k_lo[j][2] += tmp[j][2] * se1;
                                k_lo[j][3] += tmp[j][3] * se1;
                            } else {
                                k_hi[j][0] += tmp[j][0] * se0;
                                k_hi[j][1] += tmp[j][1] * se0;
                                k_hi[j][2] += tmp[j][2] * se1;
                                k_hi[j][3] += tmp[j][3] * se1;
                            }
                        }
                    }
                    if (kh == 0) {
                        __syncthreads();
                    }
                }
            }
        }

        float dot0[N_REP];
        float dot1[N_REP];
        #pragma unroll
        for (int r = 0; r < N_REP; ++r) {
            dot0[r] = 0.0f;
            dot1[r] = 0.0f;
        }
        const int t_abs0 = t0 + row0;
        const int t_abs1 = t0 + row1;
        const int v0 = (t_abs0 < T) ? 1 : 0;
        const int v1 = (t_abs1 < T) ? 1 : 0;
        const int tc0 = v0 ? t_abs0 : 0;
        const int tc1 = v1 ? t_abs1 : 0;

        float2 c0l_a[4], s0l_a[4], c1l_a[4], s1l_a[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int e0 = warp_n * 32 + j * 8 + 2 * t4;
            c0l_a[j] = load_pair_f32(cos_ptr, tc0 * D + e0, cos_is_bf16);
            s0l_a[j] = load_pair_f32(sin_ptr, tc0 * D + e0, cos_is_bf16);
            c1l_a[j] = load_pair_f32(cos_ptr, tc1 * D + e0, cos_is_bf16);
            s1l_a[j] = load_pair_f32(sin_ptr, tc1 * D + e0, cos_is_bf16);
        }

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int e0 = warp_n * 32 + j * 8 + 2 * t4;
            float2 c0l = c0l_a[j];
            float2 s0l = s0l_a[j];
            float2 c0h = cos_sym ? c0l : load_pair_f32(cos_ptr, tc0 * D + HALF + e0, cos_is_bf16);
            float2 s0h = cos_sym ? s0l : load_pair_f32(sin_ptr, tc0 * D + HALF + e0, cos_is_bf16);

            float rl0x = k_lo[j][0] * c0l.x - k_hi[j][0] * s0l.x;
            float rl0y = k_lo[j][1] * c0l.y - k_hi[j][1] * s0l.y;
            float rh0x = k_hi[j][0] * c0h.x + k_lo[j][0] * s0h.x;
            float rh0y = k_hi[j][1] * c0h.y + k_lo[j][1] * s0h.y;

            float2 c1l = c1l_a[j];
            float2 s1l = s1l_a[j];
            float2 c1h = cos_sym ? c1l : load_pair_f32(cos_ptr, tc1 * D + HALF + e0, cos_is_bf16);
            float2 s1h = cos_sym ? s1l : load_pair_f32(sin_ptr, tc1 * D + HALF + e0, cos_is_bf16);

            float rl1x = k_lo[j][2] * c1l.x - k_hi[j][2] * s1l.x;
            float rl1y = k_lo[j][3] * c1l.y - k_hi[j][3] * s1l.y;
            float rh1x = k_hi[j][2] * c1h.x + k_lo[j][2] * s1h.x;
            float rh1y = k_hi[j][3] * c1h.y + k_lo[j][3] * s1h.y;

            #pragma unroll
            for (int r = 0; r < N_REP; ++r) {
                float2 ql = *reinterpret_cast<const float2*>(&q_smem[r * D + e0]);
                float2 qh = *reinterpret_cast<const float2*>(&q_smem[r * D + HALF + e0]);
                dot0[r] += rl0x * ql.x + rl0y * ql.y + rh0x * qh.x + rh0y * qh.y;
                dot1[r] += rl1x * ql.x + rl1y * ql.y + rh1x * qh.x + rh1y * qh.y;
            }
        }

        #pragma unroll
        for (int r = 0; r < N_REP; ++r) {
            dot0[r] += __shfl_xor_sync(0xffffffffu, dot0[r], 1);
            dot0[r] += __shfl_xor_sync(0xffffffffu, dot0[r], 2);
            dot1[r] += __shfl_xor_sync(0xffffffffu, dot1[r], 1);
            dot1[r] += __shfl_xor_sync(0xffffffffu, dot1[r], 2);
        }

        if (t4 == 0) {
            #pragma unroll
            for (int r = 0; r < N_REP; ++r) {
                score_smem[((warp_m * 2 + warp_n) * 16 + g) * N_REP + r] = dot0[r];
                score_smem[((warp_m * 2 + warp_n) * 16 + g + 8) * N_REP + r] = dot1[r];
            }
        }
        __syncthreads();

        if (warp_n == 0 && t4 == 0) {
            #pragma unroll
            for (int r = 0; r < N_REP; ++r) {
                int64_t lrow = (static_cast<int64_t>(out_seq_idx) * n_kv + pid_h) * N_REP + r;
                if (v0) {
                    float val0 = (score_smem[(warp_m * 2 * 16 + g) * N_REP + r]
                                + score_smem[((warp_m * 2 + 1) * 16 + g) * N_REP + r]) * sm_scale;
                    if (causal && t_abs0 > query_position) val0 = ninf;
                    logits_ptr[lrow * max_T + t_abs0] = val0;
                }
                if (v1) {
                    float val1 = (score_smem[(warp_m * 2 * 16 + g + 8) * N_REP + r]
                                + score_smem[((warp_m * 2 + 1) * 16 + g + 8) * N_REP + r]) * sm_scale;
                    if (causal && t_abs1 > query_position) val1 = ninf;
                    logits_ptr[lrow * max_T + t_abs1] = val1;
                }
            }
        }
        if (BITS_K == 0 && token_rank_k == 0) {
            __syncthreads();
        }
    }
}

struct VResDesc {
    uint64_t packed_v_ptr;
    uint64_t scale_v_ptr;
    int32_t T;
    int32_t tokens_per_split;
    int32_t out_seq_idx;
    int32_t pad0;
};

template <int BITS_V, int N_REP>
static __device__ __forceinline__ void sm80_v_res_body(
    const VResDesc* __restrict__ descs,
    const float* __restrict__ p_ptr,
    float* __restrict__ acc_rot_partial,
    int n_kv,
    int n_splits_vr,
    int max_T
) {
    constexpr int D = 128;
    constexpr int CH = 64;
    constexpr int NS = 3;
    constexpr int ROWB = (BITS_V == 8) ? 128 : ((BITS_V == 4) ? 64 : 32);
    constexpr int LD = (N_REP <= 5) ? 8 : 16;
    constexpr int LT = 128 / LD;
    constexpr int TPT = CH / LT;
    constexpr int ACC_N = (LD == 8) ? 16 : 8;
    constexpr int BPL = ROWB / LD;
    constexpr int CODE_BYTES = CH * ROWB;
    constexpr int W_FLOATS = (N_REP + 1) * CH;
    constexpr int STAGE_BYTES = CODE_BYTES + W_FLOATS * 4;

    __shared__ __align__(16) uint8_t smem[NS * STAGE_BYTES > LT * D * 4 ? NS * STAGE_BYTES : LT * D * 4];

    const int pid_h = blockIdx.x;
    const int pid_s = blockIdx.y;
    const int pid_b = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane_d = tid % LD;
    const int lane_t = tid / LD;

    const VResDesc dsc = descs[pid_b];
    const int T = dsc.T;
    const int t_lo = pid_s * dsc.tokens_per_split;
    const int t_hi = min(t_lo + dsc.tokens_per_split, T);
    const int out_seq = dsc.out_seq_idx;
    const uint8_t* pv = reinterpret_cast<const uint8_t*>(dsc.packed_v_ptr);
    const float* sv_ptr = reinterpret_cast<const float*>(dsc.scale_v_ptr);
    const int64_t p_h_base = (static_cast<int64_t>(out_seq) * n_kv + pid_h) * N_REP;
    const int nchunks = (t_hi > t_lo) ? (t_hi - t_lo + CH - 1) / CH : 0;

    auto issue = [&](int ci) {
        uint8_t* st = smem + (ci % NS) * STAGE_BYTES;
        const int t0 = t_lo + ci * CH;
        const int n_cur = min(CH, t_hi - t0);
        #pragma unroll
        for (int i = tid; i < CODE_BYTES / 16; i += 128) {
            int row = i / (ROWB / 16);
            int ch = i % (ROWB / 16);
            int valid = (row < n_cur) ? 1 : 0;
            int t_cl = t0 + (valid ? row : 0);
            cp_async16_z(smem_u32(st + row * ROWB + ch * 16), pv + (static_cast<int64_t>(pid_h) * T + t_cl) * ROWB + ch * 16, valid);
        }
        float* ws = reinterpret_cast<float*>(st + CODE_BYTES);
        for (int i = tid; i < W_FLOATS; i += 128) {
            int r = i / CH;
            int dt = i % CH;
            int valid = (dt < n_cur) ? 1 : 0;
            int t_cl = t0 + (valid ? dt : 0);
            const float* src = (r < N_REP) ? (p_ptr + (p_h_base + r) * max_T + t_cl) : (sv_ptr + static_cast<int64_t>(pid_h) * T + t_cl);
            cp_async4_z(smem_u32(ws + i), src, valid);
        }
    };

    float acc[N_REP][ACC_N];
    #pragma unroll
    for (int r = 0; r < N_REP; ++r) {
        #pragma unroll
        for (int k = 0; k < ACC_N; ++k) {
            acc[r][k] = 0.0f;
        }
    }

    #pragma unroll
    for (int s = 0; s < NS - 1; ++s) {
        if (s < nchunks) {
            issue(s);
        }
        cp_async_commit();
    }

    for (int ci = 0; ci < nchunks; ++ci) {
        cp_async_wait_group1();
        __syncthreads();
        if (ci + NS - 1 < nchunks) {
            issue(ci + NS - 1);
        }
        cp_async_commit();
        const uint8_t* cs = smem + (ci % NS) * STAGE_BYTES;
        const float* ws = reinterpret_cast<const float*>(cs + CODE_BYTES);
        #pragma unroll
        for (int k = 0; k < TPT; ++k) {
            const int dt = lane_t + k * LT;
            const float sv = ws[N_REP * CH + dt];
            float w[N_REP];
            #pragma unroll
            for (int r = 0; r < N_REP; ++r) {
                w[r] = ws[r * CH + dt] * sv;
            }
            const uint8_t* rowp = cs + dt * ROWB + lane_d * BPL;
            if constexpr (BITS_V == 8) {
                uint32_t wd[BPL / 4];
                if constexpr (BPL == 16) {
                    uint4 v = *reinterpret_cast<const uint4*>(rowp);
                    wd[0] = v.x; wd[1] = v.y; wd[2] = v.z; wd[3] = v.w;
                } else {
                    uint2 v = *reinterpret_cast<const uint2*>(rowp);
                    wd[0] = v.x; wd[1] = v.y;
                }
                #pragma unroll
                for (int q = 0; q < BPL; ++q) {
                    float f = static_cast<float>(static_cast<int8_t>((wd[q >> 2] >> ((q & 3) * 8)) & 0xFFu));
                    #pragma unroll
                    for (int r = 0; r < N_REP; ++r) {
                        acc[r][q] += w[r] * f;
                    }
                }
            } else if constexpr (BITS_V == 4) {
                constexpr int NW = BPL / 4;
                uint32_t wd[NW];
                if constexpr (BPL == 8) {
                    uint2 v = *reinterpret_cast<const uint2*>(rowp);
                    wd[0] = v.x; wd[1] = v.y;
                } else {
                    wd[0] = *reinterpret_cast<const uint32_t*>(rowp);
                }
                #pragma unroll
                for (int x = 0; x < NW; ++x) {
                    uint32_t e = ((wd[x] & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
                    uint32_t o = (((wd[x] >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        float fe = static_cast<float>(static_cast<int8_t>((e >> (q * 8)) & 0xFFu));
                        float fo = static_cast<float>(static_cast<int8_t>((o >> (q * 8)) & 0xFFu));
                        #pragma unroll
                        for (int r = 0; r < N_REP; ++r) {
                            acc[r][x * 4 + q] += w[r] * fe;
                            acc[r][ACC_N / 2 + x * 4 + q] += w[r] * fo;
                        }
                    }
                }
            } else {
                uint32_t w32 = 0u;
                if constexpr (BPL == 4) {
                    w32 = *reinterpret_cast<const uint32_t*>(rowp);
                } else {
                    w32 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(rowp));
                }
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    uint32_t cs = (((w32 >> (s * 2)) & 0x03030303u) + 0x7E7E7E7Eu) ^ 0x80808080u;
                    #pragma unroll
                    for (int q = 0; q < BPL; ++q) {
                        float f = static_cast<float>(static_cast<int8_t>((cs >> (q * 8)) & 0xFFu));
                        #pragma unroll
                        for (int r = 0; r < N_REP; ++r) {
                            acc[r][s * BPL + q] += w[r] * f;
                        }
                    }
                }
            }
        }
    }
    cp_async_wait_all();
    __syncthreads();

    float* red = reinterpret_cast<float*>(smem);
    #pragma unroll
    for (int r = 0; r < N_REP; ++r) {
        if constexpr (BITS_V == 8) {
            #pragma unroll
            for (int k = 0; k < ACC_N; ++k) {
                red[lane_t * D + lane_d * ACC_N + k] = acc[r][k];
            }
        } else if constexpr (BITS_V == 4) {
            #pragma unroll
            for (int k = 0; k < ACC_N / 2; ++k) {
                red[lane_t * D + lane_d * (ACC_N / 2) + k] = acc[r][k];
                red[lane_t * D + 64 + lane_d * (ACC_N / 2) + k] = acc[r][ACC_N / 2 + k];
            }
        } else {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                #pragma unroll
                for (int q = 0; q < BPL; ++q) {
                    red[lane_t * D + (lane_d * BPL + q) * 4 + s] = acc[r][s * BPL + q];
                }
            }
        }
        __syncthreads();
        float s = 0.0f;
        #pragma unroll
        for (int i = 0; i < LT; ++i) {
            s += red[i * D + tid];
        }
        int64_t out_row = ((static_cast<int64_t>(out_seq) * n_splits_vr + pid_s) * n_kv + pid_h) * N_REP + r;
        acc_rot_partial[out_row * D + tid] = s;
        __syncthreads();
    }
}


struct VRankDesc {
    uint64_t uv_ptr;
    int32_t T;
    int32_t token_rank_v;
    int32_t blocks_per_split;
    int32_t pad0;
};

static __device__ __forceinline__ void load_uv_tile(
    uint8_t* uv_smem, const uint16_t* uv_ptr, int tid, int t0, int T, int rv0, int token_rank_v, int& used_async
) {
    const int ch = tid & 7;
    const int rem_r = token_rank_v - rv0;
    if (((token_rank_v & 7) == 0) && (rem_r >= 64)) {
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            int row = pass * 16 + (tid >> 3);
            int sch = ch ^ (row & 7);
            int t_abs = t0 + row;
            int valid = (t_abs < T) ? 1 : 0;
            int t_cl = valid ? t_abs : 0;
            const uint16_t* src = uv_ptr + static_cast<int64_t>(t_cl) * token_rank_v + rv0 + ch * 8;
            cp_async16_z(smem_u32(uv_smem + row * 128 + sch * 16), src, valid);
        }
        used_async = 1;
        return;
    }

    const uint64_t uv_end = reinterpret_cast<uint64_t>(uv_ptr + static_cast<int64_t>(T) * token_rank_v);
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        int row = pass * 16 + (tid >> 3);
        int sch = ch ^ (row & 7);
        int t_abs = t0 + row;
        const uint16_t* rp = (t_abs < T) ? (uv_ptr + static_cast<int64_t>(t_abs) * token_rank_v + rv0) : uv_ptr;
        uint64_t row_addr = reinterpret_cast<uint64_t>(rp);
        uint64_t base = row_addr & ~15ULL;
        int rem = static_cast<int>(row_addr & 15ULL);
        uint64_t need = static_cast<uint64_t>(8 + (rem ? 1 : 0)) * 16ULL;
        int can_vec = (t_abs < T && (base + need <= uv_end)) ? 1 : 0;

        uint4 v0 = make_uint4(0, 0, 0, 0);
        uint4 v1 = make_uint4(0, 0, 0, 0);
        if (can_vec) {
            v0 = *reinterpret_cast<const uint4*>(base + ch * 16);
            if (rem && ch == 7) {
                v1 = *reinterpret_cast<const uint4*>(base + 128);
            }
        }
        uint4 vn;
        vn.x = __shfl_down_sync(0xffffffffu, v0.x, 1, 8);
        vn.y = __shfl_down_sync(0xffffffffu, v0.y, 1, 8);
        vn.z = __shfl_down_sync(0xffffffffu, v0.z, 1, 8);
        vn.w = __shfl_down_sync(0xffffffffu, v0.w, 1, 8);
        if (ch == 7) {
            vn = v1;
        }

        uint4 out = make_uint4(0, 0, 0, 0);
        if (can_vec) {
            out = extract_u4_even(v0, vn, rem);
            if (rem_r < 64) {
                out = mask_tail_u4(out, ch * 8, rem_r);
            }
        } else if (t_abs < T) {
            out = load_u4_scalar_u16(rp, ch * 8, rem_r);
        }
        *reinterpret_cast<uint4*>(uv_smem + row * 128 + sch * 16) = out;
    }
}

static __device__ __forceinline__ void sm80_v_rank_body(
    const VRankDesc* __restrict__ descs,
    const float* __restrict__ p_ptr,
    float* __restrict__ s_partial,
    int n_q,
    int max_T,
    int rv_pad,
    int n_splits_v
) {
    const int pid_rv = blockIdx.x;
    const int pid_s = blockIdx.y;
    const int pid_bz = blockIdx.z;
    const int n_q_tiles = (n_q + 31) / 32;
    const int pid_b = pid_bz / n_q_tiles;
    const int pid_qt = pid_bz % n_q_tiles;
    const int q_base = pid_qt * 32;
    const int rv0 = pid_rv * 64;

    const VRankDesc dsc = descs[pid_b];
    const int token_rank_v = dsc.token_rank_v;
    if (rv0 >= token_rank_v) {
        return;
    }

    const int T = dsc.T;
    const uint16_t* uv_ptr = reinterpret_cast<const uint16_t*>(dsc.uv_ptr);
    const int n_blocks = (T + 63) / 64;
    const int b_lo = pid_s * dsc.blocks_per_split;
    const int b_hi = min(b_lo + dsc.blocks_per_split, n_blocks);

    __shared__ __align__(16) uint8_t p_smem[3][4096];
    __shared__ __align__(16) uint8_t uv_smem[8192];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int sub = lane >> 3;

    float acc[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            acc[j][c] = 0.0f;
        }
    }

    const int64_t p_seq_base = static_cast<int64_t>(pid_b) * n_q * max_T;
    for (int blk = b_lo; blk < b_hi; ++blk) {
        const int t0 = blk * 64;
        int uv_async = 0;
        load_uv_tile(uv_smem, uv_ptr, tid, t0, T, rv0, token_rank_v, uv_async);
        if (uv_async) {
            cp_async_commit();
        }

        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int idx = it * 128 + tid;
            int q_l = idx >> 3;
            int ch = idx & 7;
            int sch = ch ^ (q_l & 7);
            int q_abs = q_base + q_l;
            int t_abs = t0 + ch * 8;
            float f[8];
            if (q_abs < n_q) {
                const float* prow = p_ptr + p_seq_base + static_cast<int64_t>(q_abs) * max_T + t_abs;
                if ((t_abs + 8 <= T) && ((reinterpret_cast<uint64_t>(prow) & 15ULL) == 0ULL)) {
                    float4 a = *reinterpret_cast<const float4*>(prow);
                    float4 b = *reinterpret_cast<const float4*>(prow + 4);
                    f[0] = a.x; f[1] = a.y; f[2] = a.z; f[3] = a.w;
                    f[4] = b.x; f[5] = b.y; f[6] = b.z; f[7] = b.w;
                } else {
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        f[k] = (t_abs + k < T) ? prow[k] : 0.0f;
                    }
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    f[k] = 0.0f;
                }
            }
            uint16_t hi[8], mi[8], lo[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                split3_bf16(f[k], hi[k], mi[k], lo[k]);
            }
            uint4 hi4 = make_uint4(
                static_cast<uint32_t>(hi[0]) | (static_cast<uint32_t>(hi[1]) << 16),
                static_cast<uint32_t>(hi[2]) | (static_cast<uint32_t>(hi[3]) << 16),
                static_cast<uint32_t>(hi[4]) | (static_cast<uint32_t>(hi[5]) << 16),
                static_cast<uint32_t>(hi[6]) | (static_cast<uint32_t>(hi[7]) << 16)
            );
            uint4 mi4 = make_uint4(
                static_cast<uint32_t>(mi[0]) | (static_cast<uint32_t>(mi[1]) << 16),
                static_cast<uint32_t>(mi[2]) | (static_cast<uint32_t>(mi[3]) << 16),
                static_cast<uint32_t>(mi[4]) | (static_cast<uint32_t>(mi[5]) << 16),
                static_cast<uint32_t>(mi[6]) | (static_cast<uint32_t>(mi[7]) << 16)
            );
            uint4 lo4 = make_uint4(
                static_cast<uint32_t>(lo[0]) | (static_cast<uint32_t>(lo[1]) << 16),
                static_cast<uint32_t>(lo[2]) | (static_cast<uint32_t>(lo[3]) << 16),
                static_cast<uint32_t>(lo[4]) | (static_cast<uint32_t>(lo[5]) << 16),
                static_cast<uint32_t>(lo[6]) | (static_cast<uint32_t>(lo[7]) << 16)
            );
            int soff = q_l * 128 + sch * 16;
            *reinterpret_cast<uint4*>(p_smem[0] + soff) = hi4;
            *reinterpret_cast<uint4*>(p_smem[1] + soff) = mi4;
            *reinterpret_cast<uint4*>(p_smem[2] + soff) = lo4;
        }
        if (uv_async) {
            cp_async_wait_all();
        }
        __syncthreads();

        float bacc[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                bacc[j][c] = 0.0f;
            }
        }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int b_k = ks * 16 + (sub & 1) * 8 + (lane & 7);
            int n_ch0 = warp_n * 4 + (sub >> 1);
            int n_ch2 = warp_n * 4 + 2 + (sub >> 1);
            uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
            ldmatrix_x4_trans(b0, b1, b2, b3, smem_u32(uv_smem + b_k * 128 + (n_ch0 ^ (b_k & 7)) * 16));
            ldmatrix_x4_trans(b4, b5, b6, b7, smem_u32(uv_smem + b_k * 128 + (n_ch2 ^ (b_k & 7)) * 16));

            int a_row = warp_m * 16 + (sub & 1) * 8 + (lane & 7);
            int a_ch = ks * 2 + (sub >> 1);
            int a_off = a_row * 128 + (a_ch ^ (a_row & 7)) * 16;

            #pragma unroll
            for (int piece = 2; piece >= 0; --piece) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, smem_u32(p_smem[piece] + a_off));
                mma_bf16_m16n8k16(bacc[0][0], bacc[0][1], bacc[0][2], bacc[0][3], a0, a1, a2, a3, b0, b1);
                mma_bf16_m16n8k16(bacc[1][0], bacc[1][1], bacc[1][2], bacc[1][3], a0, a1, a2, a3, b2, b3);
                mma_bf16_m16n8k16(bacc[2][0], bacc[2][1], bacc[2][2], bacc[2][3], a0, a1, a2, a3, b4, b5);
                mma_bf16_m16n8k16(bacc[3][0], bacc[3][1], bacc[3][2], bacc[3][3], a0, a1, a2, a3, b6, b7);
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                acc[j][c] += bacc[j][c];
            }
        }
        __syncthreads();
    }

    const int64_t s_base = (static_cast<int64_t>(pid_b) * n_splits_v + pid_s) * n_q * rv_pad;
    const int q0 = q_base + warp_m * 16 + g;
    const int q1 = q0 + 8;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int c0 = rv0 + warp_n * 32 + j * 8 + 2 * t4;
        int c1 = c0 + 1;
        if (q0 < n_q) {
            if (c0 < token_rank_v) s_partial[s_base + static_cast<int64_t>(q0) * rv_pad + c0] = acc[j][0];
            if (c1 < token_rank_v) s_partial[s_base + static_cast<int64_t>(q0) * rv_pad + c1] = acc[j][1];
        }
        if (q1 < n_q) {
            if (c0 < token_rank_v) s_partial[s_base + static_cast<int64_t>(q1) * rv_pad + c0] = acc[j][2];
            if (c1 < token_rank_v) s_partial[s_base + static_cast<int64_t>(q1) * rv_pad + c1] = acc[j][3];
        }
    }
}

static __device__ __forceinline__ void sm80_epilogue_body(
    const int64_t* __restrict__ desc,
    const float* __restrict__ out_tail,
    const float* __restrict__ l_safe,
    const float* __restrict__ s_partial,
    const float* __restrict__ acc_rot_partial,
    void* __restrict__ out,
    int n_kv,
    int n_rep,
    int rv_pad,
    int n_splits_v,
    int n_splits_vr,
    int out_is_bf16
) {
    extern __shared__ __align__(16) float esm[];
    const int q = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int n_q = n_kv * n_rep;
    const int h = q / n_rep;
    const int64_t* dd = desc + static_cast<int64_t>(b) * 7;
    const uint16_t* mv = reinterpret_cast<const uint16_t*>(dd[0]);
    const float* rot = reinterpret_cast<const float*>(dd[1]);
    const int T = static_cast<int>(dd[2]);
    const int rv = static_cast<int>(dd[3]);
    const int slot = static_cast<int>(dd[4]);
    const int has_rv = static_cast<int>(dd[5]);
    const int spl = static_cast<int>(dd[6]);
    const int64_t row_id = static_cast<int64_t>(b) * n_q + q;
    float* s_sm = esm;
    float* rc_sm = esm + rv_pad;
    float* red = rc_sm + 128;
    float* red8 = red + 128;
    if (T > 0) {
        const float* sp_base = s_partial + (static_cast<int64_t>(b) * n_splits_v * n_q + q) * rv_pad;
        const int64_t sp_stride = static_cast<int64_t>(n_q) * rv_pad;
        const int ln = tid & 31;
        const int sg = tid >> 5;
        for (int base = 0; base < rv; base += 32) {
            const int i = base + ln;
            float a = 0.0f;
            if (i < rv) {
                #pragma unroll 4
                for (int sp = sg; sp < n_splits_v; sp += 8) {
                    a += sp_base[sp * sp_stride + i];
                }
            }
            red8[sg * 32 + ln] = a;
            __syncthreads();
            if (tid < 32 && i < rv) {
                float t = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    t += red8[k * 32 + ln];
                }
                s_sm[i] = t;
            }
            __syncthreads();
        }
        if (has_rv) {
            const float* rp_base = acc_rot_partial + (static_cast<int64_t>(b) * n_splits_vr * n_q + q) * 128;
            const int64_t rp_stride = static_cast<int64_t>(n_q) * 128;
            const int col = tid & 127;
            const int g2 = tid >> 7;
            float a = 0.0f;
            #pragma unroll 4
            for (int sp = g2; sp < spl; sp += 2) {
                a += rp_base[sp * rp_stride + col];
            }
            if (g2 == 1) {
                red[col] = a;
            }
            __syncthreads();
            if (g2 == 0) {
                rc_sm[col] = a + red[col];
            }
        }
    }
    __syncthreads();
    const int dc = tid & 127;
    const int hf = tid >> 7;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    if (T > 0) {
        const uint16_t* mvp = mv + (static_cast<int64_t>(slot) * n_kv + h) * rv * 128 + dc;
        const int half_r = (rv + 1) >> 1;
        const int r_lo = hf * half_r;
        const int r_hi = min(rv, r_lo + half_r);
        int r = r_lo;
        #pragma unroll 2
        for (; r + 3 < r_hi; r += 4) {
            const float m0 = __uint_as_float(static_cast<uint32_t>(mvp[static_cast<int64_t>(r) * 128]) << 16);
            const float m1 = __uint_as_float(static_cast<uint32_t>(mvp[static_cast<int64_t>(r + 1) * 128]) << 16);
            const float m2 = __uint_as_float(static_cast<uint32_t>(mvp[static_cast<int64_t>(r + 2) * 128]) << 16);
            const float m3 = __uint_as_float(static_cast<uint32_t>(mvp[static_cast<int64_t>(r + 3) * 128]) << 16);
            acc0 += s_sm[r] * m0;
            acc1 += s_sm[r + 1] * m1;
            acc2 += s_sm[r + 2] * m2;
            acc3 += s_sm[r + 3] * m3;
        }
        for (; r < r_hi; ++r) {
            acc0 += s_sm[r] * __uint_as_float(static_cast<uint32_t>(mvp[static_cast<int64_t>(r) * 128]) << 16);
        }
        if (has_rv) {
            const float* rtp = rot + dc;
            #pragma unroll 4
            for (int di = hf * 64; di < hf * 64 + 64; di += 4) {
                acc0 += rc_sm[di] * rtp[di * 128];
                acc1 += rc_sm[di + 1] * rtp[(di + 1) * 128];
                acc2 += rc_sm[di + 2] * rtp[(di + 2) * 128];
                acc3 += rc_sm[di + 3] * rtp[(di + 3) * 128];
            }
        }
    }
    const float part = (acc0 + acc1) + (acc2 + acc3);
    if (hf == 1) {
        red[dc] = part;
    }
    __syncthreads();
    if (hf == 0) {
        const float tot = (out_tail[row_id * 128 + dc] + (part + red[dc])) / l_safe[row_id];
        if (out_is_bf16) {
            reinterpret_cast<uint16_t*>(out)[row_id * 128 + dc] = f32_to_bf16_rn(tot);
        } else {
            reinterpret_cast<float*>(out)[row_id * 128 + dc] = tot;
        }
    }
}

#define DEF_EPI() \
extern "C" __global__ void __launch_bounds__(256) sm80_epilogue_kernel( \
    const int64_t* desc, const float* out_tail, const float* l_safe, const float* s_partial, \
    const float* acc_rot_partial, void* out, int n_kv, int n_rep, int rv_pad, int n_splits_v, \
    int n_splits_vr, int out_is_bf16 \
) { \
    sm80_epilogue_body(desc, out_tail, l_safe, s_partial, acc_rot_partial, out, n_kv, n_rep, rv_pad, \
        n_splits_v, n_splits_vr, out_is_bf16); \
}

static __device__ __forceinline__ float sm_block_max(float v, float* red, int tid) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    __syncthreads();
    if ((tid & 31) == 0) {
        red[tid >> 5] = v;
    }
    __syncthreads();
    float r = red[0];
    #pragma unroll
    for (int k = 1; k < 16; ++k) {
        r = fmaxf(r, red[k]);
    }
    return r;
}

static __device__ __forceinline__ float sm_block_sum(float v, float* red, int tid) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    __syncthreads();
    if ((tid & 31) == 0) {
        red[tid >> 5] = v;
    }
    __syncthreads();
    float r = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        r += red[k];
    }
    return r;
}

static __device__ __forceinline__ float4 ld_f4_any(const void* base, int64_t idx, int is_bf16) {
    if (is_bf16) {
        const uint2 w = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(base) + idx);
        return make_float4(__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xFFFF0000u),
                           __uint_as_float(w.y << 16), __uint_as_float(w.y & 0xFFFF0000u));
    }
    return *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(base) + idx);
}

static __device__ __forceinline__ void sm80_softmax_body(
    const int64_t* __restrict__ desc,
    const int* __restrict__ step_meta,
    int has_step_meta,
    float* __restrict__ logits,
    float* __restrict__ l_safe,
    float* __restrict__ out_tail,
    int* __restrict__ nonfinite,
    int n_kv,
    int n_rep,
    int max_T,
    float sm_scale,
    int causal,
    int q_is_bf16
) {
    __shared__ float red[16];
    __shared__ float ored[16][128];
    const int q = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_q = n_kv * n_rep;
    const int h = q / n_rep;
    const int64_t* dd = desc + static_cast<int64_t>(b) * 7;
    const void* q_ptr = reinterpret_cast<const void*>(dd[0]);
    const void* tk_ptr = reinterpret_cast<const void*>(dd[1]);
    const void* tv_ptr = reinterpret_cast<const void*>(dd[2]);
    const int T = static_cast<int>(dd[3]);
    int T_tail = static_cast<int>(dd[4]);
    int qpos = static_cast<int>(dd[5]);
    const int64_t t_sh = dd[6];
    if (has_step_meta) {
        T_tail = step_meta[0];
        qpos = step_meta[1];
    }
    const int64_t row_id = static_cast<int64_t>(b) * n_q + q;
    float* row = logits + row_id * max_T;
    const int vec = ((max_T & 3) == 0) ? 1 : 0;
    const float ninf = neg_inf_f32();

    float m = ninf;
    if (vec) {
        for (int i = tid * 4; i < T; i += 2048) {
            float4 x = *reinterpret_cast<const float4*>(row + i);
            m = fmaxf(m, x.x);
            if (i + 1 < T) m = fmaxf(m, x.y);
            if (i + 2 < T) m = fmaxf(m, x.z);
            if (i + 3 < T) m = fmaxf(m, x.w);
        }
    } else {
        for (int i = tid; i < T; i += 512) {
            m = fmaxf(m, row[i]);
        }
    }
    const float4 qv = ld_f4_any(q_ptr, static_cast<int64_t>(q) * 128 + lane * 4, q_is_bf16);
    for (int tt = warp; tt < T_tail; tt += 16) {
        const float4 kv = ld_f4_any(tk_ptr, h * t_sh + static_cast<int64_t>(tt) * 128 + lane * 4, q_is_bf16);
        float d = kv.x * qv.x + kv.y * qv.y + kv.z * qv.z + kv.w * qv.w;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            d += __shfl_xor_sync(0xffffffffu, d, o);
        }
        const float sc = d * sm_scale;
        const int valid = (!causal || qpos >= T + tt) ? 1 : 0;
        if (valid) {
            m = fmaxf(m, sc);
        }
    }
    m = sm_block_max(m, red, tid);
    const float m_safe = (m == ninf || m == -ninf) ? 0.0f : m;

    float l = 0.0f;
    if (vec) {
        for (int i = tid * 4; i < T; i += 2048) {
            float4 x = *reinterpret_cast<const float4*>(row + i);
            float4 pv;
            pv.x = expf(x.x - m_safe);
            pv.y = (i + 1 < T) ? expf(x.y - m_safe) : 0.0f;
            pv.z = (i + 2 < T) ? expf(x.z - m_safe) : 0.0f;
            pv.w = (i + 3 < T) ? expf(x.w - m_safe) : 0.0f;
            l += (pv.x + pv.y) + (pv.z + pv.w);
            if (i + 3 < T) {
                *reinterpret_cast<float4*>(row + i) = pv;
            } else {
                row[i] = pv.x;
                if (i + 1 < T) row[i + 1] = pv.y;
                if (i + 2 < T) row[i + 2] = pv.z;
            }
        }
    } else {
        for (int i = tid; i < T; i += 512) {
            const float pv = expf(row[i] - m_safe);
            row[i] = pv;
            l += pv;
        }
    }
    float4 oacc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float lt = 0.0f;
    for (int tt = warp; tt < T_tail; tt += 16) {
        const float4 kv = ld_f4_any(tk_ptr, h * t_sh + static_cast<int64_t>(tt) * 128 + lane * 4, q_is_bf16);
        float d = kv.x * qv.x + kv.y * qv.y + kv.z * qv.z + kv.w * qv.w;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            d += __shfl_xor_sync(0xffffffffu, d, o);
        }
        const float sc = d * sm_scale;
        const int valid = (!causal || qpos >= T + tt) ? 1 : 0;
        const float pt = valid ? expf(sc - m_safe) : 0.0f;
        if (lane == 0) {
            lt += pt;
        }
        const float4 vv = ld_f4_any(tv_ptr, h * t_sh + static_cast<int64_t>(tt) * 128 + lane * 4, q_is_bf16);
        oacc.x += pt * vv.x;
        oacc.y += pt * vv.y;
        oacc.z += pt * vv.z;
        oacc.w += pt * vv.w;
    }
    l = sm_block_sum(l + lt, red, tid);
    ored[warp][lane * 4 + 0] = oacc.x;
    ored[warp][lane * 4 + 1] = oacc.y;
    ored[warp][lane * 4 + 2] = oacc.z;
    ored[warp][lane * 4 + 3] = oacc.w;
    __syncthreads();
    if (tid < 128) {
        float o = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            o += ored[k][tid];
        }
        out_tail[row_id * 128 + tid] = o;
    }
    if (tid == 0) {
        const int is_nf = (l != l) || (fabsf(l) == -ninf) || (m != m) || (m == -ninf);
        if (is_nf) {
            nonfinite[0] = 1;
        }
        l_safe[row_id] = (l == 0.0f) ? 1.0f : l;
    }
}

#define DEF_SM() \
extern "C" __global__ void __launch_bounds__(512) sm80_softmax_kernel( \
    const int64_t* desc, const int* step_meta, int has_step_meta, float* logits, float* l_safe, \
    float* out_tail, int* nonfinite, int n_kv, int n_rep, int max_T, float sm_scale, int causal, int q_is_bf16 \
) { \
    sm80_softmax_body(desc, step_meta, has_step_meta, logits, l_safe, out_tail, nonfinite, n_kv, n_rep, \
        max_T, sm_scale, causal, q_is_bf16); \
}

#define DEF_K(B, M, R) \
extern "C" __global__ void __launch_bounds__(256, 2) sm80_k_scores_kernel_b##B##_m##M##_r##R( \
    const KDesc* descs, const void* r0, const void* r1, const void* r2, float* logits, \
    int n_kv, int batch, int max_T, float sm_scale, float s1, float s2, float s3, float inv_rot_scale, \
    int causal, int cos_sym, int q_is_bf16, int cos_is_bf16 \
) { \
    sm80_k_scores_body<B, M, R>( \
        descs, r0, r1, r2, logits, n_kv, batch, max_T, sm_scale, s1, s2, s3, inv_rot_scale, \
        causal, cos_sym, q_is_bf16, cos_is_bf16 \
    ); \
}

#define DEF_VR(B, R) \
extern "C" __global__ void __launch_bounds__(128, 4) sm80_v_res_kernel_b##B##_r##R( \
    const VResDesc* descs, const float* p_ptr, float* acc_rot_partial, \
    int n_kv, int n_splits_vr, int max_T \
) { \
    sm80_v_res_body<B, R>(descs, p_ptr, acc_rot_partial, n_kv, n_splits_vr, max_T); \
}

#define DEF_VRANK() \
extern "C" __global__ void __launch_bounds__(128, 4) sm80_v_rank_kernel( \
    const VRankDesc* descs, const float* p_ptr, float* s_partial, \
    int n_q, int max_T, int rv_pad, int n_splits_v \
) { \
    sm80_v_rank_body(descs, p_ptr, s_partial, n_q, max_T, rv_pad, n_splits_v); \
}
