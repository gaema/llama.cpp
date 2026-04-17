//
// SPDX-License-Identifier: MIT
//
// Xe2 INT4 DPAS GEMV -- Q4_K superblock variant.
//
// Q4_K_M / Q4_K_S share the same superblock struct (block_q4_K):
//   fp16 d                 -- super-scale
//   fp16 dmin              -- super-min
//   uint8 scales[12]       -- 8 pairs of 6-bit (scale, min)
//   uint8 qs[QK_K/2]       -- 128 bytes of packed nibbles = 256 INT4 weights
//
// DPAS tile: A=int8[1,32] row, B=half[32,16] col, C=float[1,16].
// K=32 exactly spans one 32-wide Q4_K sub-block, so each DPAS hop gets
// exactly one (scale, min) pair -- no scale-boundary hair.
//
// Eight DPAS.INT4.K32 issues cover a full 256-weight superblock.
//

#ifndef GGML_SYCL_MMVQ_XMX_Q4_K_HPP
#define GGML_SYCL_MMVQ_XMX_Q4_K_HPP

#include "common.hpp"
#include "dpct/helper.hpp"

void mul_mat_vec_q4_K_xmx_q8_1_sycl(const void * vx, const void * vy, float * dst,
                                    int ncols, int nrows, dpct::queue_ptr stream);

#endif
