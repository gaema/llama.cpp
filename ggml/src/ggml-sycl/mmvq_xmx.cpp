//
// SPDX-License-Identifier: MIT
//
// Xe2 INT4 DPAS GEMV -- Q4_0 x Q8_1 -> fp32 tile kernel.
//
// Block layout recap (matches ggml-common.h block_q4_0):
//   one block = fp16 scale d + 16 bytes of packed nibbles = 18 bytes
//   one block carries 32 INT4 weights (QK4_0 = 32, QI4_0 = 4)
//
// DPAS tile we emit (N=16 SIMD lanes = one sub-group):
//   A  = int8[1, 32]  row major   <- one Q4_0 block's 32 unpacked nibbles
//   B  = half[32, 16] col major   <- 32 activations x 16 output rows
//   C  = float[1, 16] accumulator (per-sub-block, discarded after fold)
//   acc = dpas.8x16x32.s4.hf      (one instruction per Q4_0 block)
//
// K=32 (one Q4_0 block) instead of K=64 (two blocks) keeps scale fixup
// trivial: one (d_row, d_y) pair per DPAS issue, applied via a per-lane
// scalar fold after each joint_matrix_mad.  The plan (section 3 P1)
// notes K=64 is possible; K=32 here mirrors the Q4_K strategy in
// mmvq_xmx_q4_k.cpp and avoids cross-block scale hair.
//
// One work-group owns 16 output rows, fans K across one sub-group.
// With 320 sub-group slots on B50 and ~2048-4096 output rows on a
// typical FFN, we get ~128-256 work-groups.
//
// Activations: block_q8_1 is int8 + fp16(d,s).  We dequantise to fp16
// on the fly into SLM (32 halves per iter = 64 B per sub-group) -- cheap
// since the activation vector is tiny at decode (batch=1).
//

#include "mmvq_xmx.hpp"
#include "common.hpp"
#include "quants.hpp"

#include <sycl/ext/oneapi/matrix/matrix.hpp>

namespace syclmat = sycl::ext::oneapi::experimental::matrix;

static constexpr int XMX_Q4_0_K  = 32;   // one Q4_0 block per DPAS issue
static constexpr int XMX_Q4_0_N  = 16;   // DPAS N tile == sub-group lanes
static constexpr int XMX_Q4_0_SG = 16;   // Xe2 native SIMD

// Unpack 32 Q4_0 nibbles from 16 packed bytes into unsigned int8 (0..15).
// The -8 bias is folded outside DPAS via a per-block correction term.
static __dpct_inline__
void unpack_q4_0_32(const uint8_t * __restrict__ qs, int8_t * __restrict__ out32) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint8_t b = qs[i];
        out32[i]      = (int8_t)(b & 0x0F);        // low nibble
        out32[16 + i] = (int8_t)((b >> 4) & 0x0F); // high nibble
    }
}

static void mul_mat_vec_q4_0_xmx_kernel(const void * __restrict__ vx,
                                        const void * __restrict__ vy,
                                        float * __restrict__ dst,
                                        int ncols, int nrows,
                                        const sycl::nd_item<3> & it) {
    const int row_tile = it.get_group(2);
    const int row0     = row_tile * XMX_Q4_0_N;
    if (row0 >= nrows) return;

    auto sg = it.get_sub_group();
    const int lane = sg.get_local_linear_id();

    const int blocks_per_row = ncols / QK4_0;   // QK4_0 = 32
    const int my_row         = row0 + lane;

    const block_q4_0 * x = (const block_q4_0 *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    syclmat::joint_matrix<sycl::sub_group, int8_t,  syclmat::use::a,
                          1, XMX_Q4_0_K, syclmat::layout::row_major>  A;
    syclmat::joint_matrix<sycl::sub_group, sycl::half, syclmat::use::b,
                          XMX_Q4_0_K, XMX_Q4_0_N, syclmat::layout::col_major> B;
    syclmat::joint_matrix<sycl::sub_group, float, syclmat::use::accumulator,
                          1, XMX_Q4_0_N> C;

    // Per-lane running total for THIS lane's output row.  Lane `l`
    // accumulates row (row0 + l)'s final scalar; DPAS output is
    // distributed across C's 16 cols, one col per lane.
    float acc_lane = 0.0f;

    auto & act_slm = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        sycl::half[XMX_Q4_0_K]>(it.get_group());

    for (int kb = 0; kb < blocks_per_row; ++kb) {
        // --- 1. Unpack 32 nibbles for THIS lane's row.
        int8_t a_unpacked[XMX_Q4_0_K];
        sycl::half d_row = sycl::half(0.0f);
        if (my_row < nrows) {
            const block_q4_0 * b0 = &x[my_row * blocks_per_row + kb];
            unpack_q4_0_32(b0->qs, a_unpacked);
            d_row = b0->d;
        } else {
            #pragma unroll
            for (int i = 0; i < XMX_Q4_0_K; ++i) a_unpacked[i] = 0;
        }

        syclmat::joint_matrix_load(sg, A, sycl::multi_ptr<int8_t,
            sycl::access::address_space::private_space>(a_unpacked),
            XMX_Q4_0_K);

        // --- 2. Dequant activations for THIS kb into SLM.
        // block_q8_1 has int8 qs[32] + fp16(d,s).  Two halves per lane.
        {
            const block_q8_1 * yb = &y[kb];
            const float d_y = (float)yb->ds[0];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int idx = lane * 2 + i;
                act_slm[idx] = sycl::half((float)yb->qs[idx] * d_y);
            }
        }
        sycl::group_barrier(sg);

        // --- 3. Activation sum (shared across all rows in the tile --
        // one reduction per kb).
        float act_sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < XMX_Q4_0_K; ++i) act_sum += float(act_slm[i]);

        syclmat::joint_matrix_load(sg, B, sycl::multi_ptr<sycl::half,
            sycl::access::address_space::local_space>(act_slm),
            XMX_Q4_0_K);

        // --- 4. DPAS.  C := sum_k nibble_k * act_k_dequant for each
        //        row in the tile.  nibble range [0, 15].
        syclmat::joint_matrix_fill(sg, C, 0.0f);
        syclmat::joint_matrix_mad(sg, C, A, B, C);

        // --- 5. Extract THIS lane's slot (col == lane) from C and fold
        //        in d_row and the -8 bias:
        //   real_dot = d_row * (sum nibble*act_dequant - 8 * sum act_dequant)
        //            = d_row * (C[lane] - 8 * act_sum)
        const float d_row_f = (float)d_row;
        syclmat::joint_matrix_apply(sg, C,
            [&](float & v, size_t /*r*/, size_t c) {
                if ((int)c == lane) {
                    acc_lane += d_row_f * (v - 8.0f * act_sum);
                }
            });

        sycl::group_barrier(sg);
    }

    if (my_row < nrows) {
        dst[my_row] = acc_lane;
    }
}

void mul_mat_vec_q4_0_xmx_q8_1_sycl(const void * vx, const void * vy, float * dst,
                                    int ncols, int nrows, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK4_0 == 0);

    const int num_tiles = ceil_div(nrows, XMX_Q4_0_N);
    const sycl::range<3> global(1, 1, num_tiles * XMX_Q4_0_SG);
    const sycl::range<3> local (1, 1, XMX_Q4_0_SG);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(global, local),
            [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(XMX_Q4_0_SG)]] {
                mul_mat_vec_q4_0_xmx_kernel(vx, vy, dst, ncols, nrows, it);
            });
    });
}
