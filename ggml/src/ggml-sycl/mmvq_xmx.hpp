//
// SPDX-License-Identifier: MIT
//
// Xe2 (Battlemage) INT4 DPAS kernels for ggml-sycl decode-time GEMV.
//
// These variants are selected only when gpu_is_xe2() is true (see
// sycl_hw.hpp -- Xe1 has INT8 DPAS but no INT4 tile, pre-Xe has no DPAS
// at all).  On non-Xe2 devices the existing DP4A-based mul_mat_vec_q
// kernels in mmvq.cpp remain the default.
//
// Two implementations sit behind one header so the call site in mmvq.cpp
// does not have to care which lowering path the compiler takes:
//
//   1. Preferred:  joint_matrix<int4_t, Use=a, 1, 64, row_major>  (SYCL
//      2020 matrix extension).  icpx >= 2025.2 lowers this to a native
//      `dpas.8x16x64.s4.hf` on Xe2 -- confirm via IGC shader dump.
//   2. Fallback:   OCL interop using
//      cl_intel_subgroup_matrix_multiply_accumulate_int4_float16
//      (enabled by defining GGML_SYCL_XMX_USE_OCL_INTEROP).  Guaranteed
//      to hit the hardware instruction, regardless of icpx version.
//
// Only Q4_0 is provided here.  Q4_K_M lives in its own header
// (mmvq_xmx_q4_k.hpp) because its superblock layout is different enough
// to warrant a separate tile strategy (K=32, eight sub-blocks per SB).
//

#ifndef GGML_SYCL_MMVQ_XMX_HPP
#define GGML_SYCL_MMVQ_XMX_HPP

#include "common.hpp"

#include "dpct/helper.hpp"

// Launches the Xe2 INT4 DPAS Q4_0 x Q8_1 matvec.  Layout is identical to
// the existing mul_mat_vec_q4_0_q8_1_sycl (block_q4_0 rows in vx, padded
// block_q8_1 activations in vy, fp32 result in dst), so callers can swap
// between the two on the strength of the device tier alone.
//
// Preconditions:
//   * ncols % 64 == 0    (K-tile is 64 Q4_0 weights = two Q4_0 blocks)
//   * device has ext_intel_matrix aspect and tier == XE2
//   * sub-group size 16 is supported by the queue's device (Xe2 native)
void mul_mat_vec_q4_0_xmx_q8_1_sycl(const void * vx, const void * vy, float * dst,
                                    int ncols, int nrows, dpct::queue_ptr stream);

#endif // GGML_SYCL_MMVQ_XMX_HPP
