//
// SPDX-License-Identifier: MIT
//
// Xe2 INT4 DPAS GEMV -- Q4_K_M / Q4_K_S.
//
// Plan reference: sycl-moe-optimization.md section 3 P2.
//
// Tile decisions:
//   * K=32 (not 64): aligns each DPAS issue with one Q4_K sub-block so
//     scale / min application stays out of the matmul and reduces to one
//     MAD per lane per sub-block.
//   * N=16: one sub-group, one DPAS issue per sub-block.
//   * 8 iterations per superblock (QK_K / 32 = 8).
//
// Each sub-block contributes:
//   sum_k nibble(k) * act(k) * (d * sc6) - (dmin * m6) * sum_k act(k)
// DPAS computes sum_k nibble(k) * act_fp16(k), then we apply
// (d * sc6) and (-dmin * m6 * act_sum) in a joint_matrix_apply pass.
//

#include "mmvq_xmx_q4_k.hpp"
#include "common.hpp"
#include "quants.hpp"

#include <sycl/ext/oneapi/matrix/matrix.hpp>

namespace syclmat = sycl::ext::oneapi::experimental::matrix;

static constexpr int XMX_Q4K_K  = 32;
static constexpr int XMX_Q4K_N  = 16;
static constexpr int XMX_Q4K_SG = 16;

// Unpack 32 nibbles from 16 packed bytes into signed int8 values.
// Q4_K is unsigned-nibble (value in [0, 15]); the bias is folded into
// the post-DPAS correction via `m6`.
static __dpct_inline__
void unpack_q4_k_32(const uint8_t * __restrict__ qs, int8_t * __restrict__ out32) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint8_t b = qs[i];
        out32[i]      = (int8_t)(b & 0x0F);
        out32[16 + i] = (int8_t)((b >> 4) & 0x0F);
    }
}

// Decode the 6-bit scale and 6-bit min for sub-block `sb` (0..7)
// from the 12-byte packed `scales[]` field.  Layout follows the CPU
// reference in ggml-quants.c :: get_scale_min_k4.
static __dpct_inline__
void get_q4_k_scale_min(const uint8_t * __restrict__ scales, int sb,
                        uint8_t * sc, uint8_t * m) {
    if (sb < 4) {
        *sc = scales[sb]       & 63;
        *m  = scales[sb + 4]   & 63;
    } else {
        *sc = (scales[sb + 4]    & 0x0F) | ((scales[sb - 4] >> 6) << 4);
        *m  = (scales[sb + 4] >>  4)     | ((scales[sb - 0] >> 6) << 4);
    }
}

static void mul_mat_vec_q4_K_xmx_kernel(const void * __restrict__ vx,
                                        const void * __restrict__ vy,
                                        float * __restrict__ dst,
                                        int ncols, int nrows,
                                        const sycl::nd_item<3> & it) {
    const int row_tile = it.get_group(2);
    const int row0     = row_tile * XMX_Q4K_N;
    if (row0 >= nrows) return;

    auto sg = it.get_sub_group();
    const int lane = sg.get_local_linear_id();

    const int superblocks_per_row = ncols / QK_K;   // QK_K = 256

    const block_q4_K * x = (const block_q4_K *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    syclmat::joint_matrix<sycl::sub_group, int8_t,  syclmat::use::a,
                          1, XMX_Q4K_K, syclmat::layout::row_major> A;
    syclmat::joint_matrix<sycl::sub_group, sycl::half, syclmat::use::b,
                          XMX_Q4K_K, XMX_Q4K_N, syclmat::layout::col_major> B;
    syclmat::joint_matrix<sycl::sub_group, float, syclmat::use::accumulator,
                          1, XMX_Q4K_N> C_row;

    // Per-lane running total for this lane's row.  DPAS output is
    // distributed across the 16 lanes; we fold each sub-block's
    // contribution into acc_lane immediately so we only need a single
    // joint_matrix per iter.
    float acc_lane = 0.0f;

    auto & act_slm = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        sycl::half[XMX_Q4K_K]>(it.get_group());

    for (int sb_idx = 0; sb_idx < superblocks_per_row; ++sb_idx) {
        const int y_base_block = sb_idx * (QK_K / QK8_1);   // 2 q8_1 blocks/sb

        const int my_row = row0 + lane;

        sycl::half d_sb    = sycl::half(0.0f);
        sycl::half dmin_sb = sycl::half(0.0f);
        const block_q4_K * sb_ptr = (my_row < nrows)
            ? &x[my_row * superblocks_per_row + sb_idx] : nullptr;
        if (sb_ptr) {
            d_sb    = sb_ptr->GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d;
            dmin_sb = sb_ptr->GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin;
        }

        for (int sb = 0; sb < 8; ++sb) {
            int8_t a_unpacked[XMX_Q4K_K];
            if (sb_ptr) {
                unpack_q4_k_32(sb_ptr->qs + sb * 16, a_unpacked);
            } else {
                #pragma unroll
                for (int i = 0; i < XMX_Q4K_K; ++i) a_unpacked[i] = 0;
            }

            uint8_t sc6 = 0, m6 = 0;
            if (sb_ptr) get_q4_k_scale_min(sb_ptr->scales, sb, &sc6, &m6);

            syclmat::joint_matrix_load(sg, A, sycl::multi_ptr<int8_t,
                sycl::access::address_space::private_space>(a_unpacked),
                XMX_Q4K_K);

            // Dequant 32 activations (shared across all rows) into SLM.
            // Two q8_1 blocks per superblock, each 32 int8s.
            {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int idx = lane * 2 + i;
                    const block_q8_1 * yb = &y[y_base_block + sb / 2];
                    const int loc = (sb % 2) * 32 + idx;
                    const float q = (float)yb->qs[loc];
                    const float d = (float)yb->ds[0];
                    act_slm[idx] = sycl::half(q * d);
                }
            }
            sycl::group_barrier(sg);

            syclmat::joint_matrix_load(sg, B, sycl::multi_ptr<sycl::half,
                sycl::access::address_space::local_space>(act_slm),
                XMX_Q4K_K);

            syclmat::joint_matrix_fill(sg, C_row, 0.0f);
            syclmat::joint_matrix_mad(sg, C_row, A, B, C_row);

            float act_sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < XMX_Q4K_K; ++i) act_sum += float(act_slm[i]);

            const float s = float(d_sb)    * (float)sc6;
            const float m = float(dmin_sb) * (float)m6;

            // Fold this lane's output slot into per-row accumulator.
            syclmat::joint_matrix_apply(sg, C_row,
                [&](float & v, size_t /*r*/, size_t c) {
                    if ((int)c == lane) {
                        acc_lane += s * v - m * act_sum;
                    }
                });

            sycl::group_barrier(sg);
        }
    }

    if (row0 + lane < nrows) {
        dst[row0 + lane] = acc_lane;
    }
}

void mul_mat_vec_q4_K_xmx_q8_1_sycl(const void * vx, const void * vy, float * dst,
                                    int ncols, int nrows, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);

    const int num_tiles = ceil_div(nrows, XMX_Q4K_N);
    const sycl::range<3> global(1, 1, num_tiles * XMX_Q4K_SG);
    const sycl::range<3> local (1, 1, XMX_Q4K_SG);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(global, local),
            [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(XMX_Q4K_SG)]] {
                mul_mat_vec_q4_K_xmx_kernel(vx, vy, dst, ncols, nrows, it);
            });
    });
}
