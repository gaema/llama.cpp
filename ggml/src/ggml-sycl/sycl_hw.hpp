#ifndef SYCL_HW_HPP
#define SYCL_HW_HPP

#include <algorithm>
#include <stdio.h>
#include <vector>
#include <map>

#include <sycl/sycl.hpp>

namespace syclex = sycl::ext::oneapi::experimental;
using gpu_arch = sycl::ext::oneapi::experimental::architecture;

// Intel GPU architecture tier used by the ggml-sycl backend to pick kernels.
// Ordered so `tier >= XE2` is a cheap compile-time / runtime check.
enum class sycl_intel_gpu_tier : int {
    UNKNOWN     = 0,
    PRE_XE      = 1,   // Gen9/Gen11/Gen12 (no DPAS)
    XE1         = 2,   // Alchemist/DG2/PVC  (INT8 DPAS, no INT4)
    XE2         = 3,   // Battlemage BMG     (INT4 DPAS)
    XE3_OR_LATER= 4,   // future
};

struct sycl_hw_info {
    syclex::architecture arch;
    int32_t device_id;
    sycl_intel_gpu_tier tier;
    bool has_xmx;           // ext_intel_matrix aspect
    bool has_int4_dpas;     // DPAS A=int4 tile (Xe2+)
};

sycl_hw_info get_device_hw_info(sycl::device *device_ptr);

// True when we should dispatch the INT4 XMX/DPAS kernel variants.
static inline bool sycl_gpu_is_xe2_or_later(const sycl_hw_info & hw) {
    return hw.has_int4_dpas;
}

#endif // SYCL_HW_HPP
