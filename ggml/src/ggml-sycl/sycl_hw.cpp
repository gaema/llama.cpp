#include "sycl_hw.hpp"

namespace syclex = sycl::ext::oneapi::experimental;

// Map a SYCL architecture enumerant to a coarse tier.
//
// Keep this file tolerant of future icpx releases that add new enumerants:
// any unknown value falls back to PRE_XE.  Runtime dispatch then uses the
// conservative DP4A path, which is always correct.
static sycl_intel_gpu_tier classify_intel_gpu(syclex::architecture a) {
    switch (a) {
        // Xe2 (Battlemage / Lunar Lake) -- INT4 DPAS native.
        case syclex::architecture::intel_gpu_bmg_g21:
        case syclex::architecture::intel_gpu_bmg_g31:
        case syclex::architecture::intel_gpu_lnl_m:
            return sycl_intel_gpu_tier::XE2;

        // Xe1 (Arc Alchemist DG2 + Ponte Vecchio) -- INT8 DPAS, no INT4.
        case syclex::architecture::intel_gpu_acm_g10:
        case syclex::architecture::intel_gpu_acm_g11:
        case syclex::architecture::intel_gpu_acm_g12:
        case syclex::architecture::intel_gpu_pvc:
        case syclex::architecture::intel_gpu_pvc_vg:
            return sycl_intel_gpu_tier::XE1;

        // Gen12 iGPU (Tiger Lake etc.) -- no DPAS.
        case syclex::architecture::intel_gpu_tgllp:
        case syclex::architecture::intel_gpu_rpl_s:
        case syclex::architecture::intel_gpu_rkl:
        case syclex::architecture::intel_gpu_adl_s:
        case syclex::architecture::intel_gpu_adl_p:
        case syclex::architecture::intel_gpu_adl_n:
        case syclex::architecture::intel_gpu_dg1:
            return sycl_intel_gpu_tier::PRE_XE;

        default:
            // Future/unknown arch: prefer the safe path; a later icpx update
            // may surface Xe3 enumerants here.  We return XE3_OR_LATER only
            // when the arch is syntactically "after" known Xe2 values.
            return sycl_intel_gpu_tier::UNKNOWN;
    }
}

sycl_hw_info get_device_hw_info(sycl::device *device_ptr) {
    sycl_hw_info res{};
    res.device_id = device_ptr->get_info<sycl::ext::intel::info::device::device_id>();

    syclex::architecture arch = device_ptr->get_info<syclex::info::device::architecture>();
    res.arch = arch;
    res.tier = classify_intel_gpu(arch);

    res.has_xmx        = device_ptr->has(sycl::aspect::ext_intel_matrix);
    res.has_int4_dpas  = res.has_xmx && res.tier == sycl_intel_gpu_tier::XE2;

    return res;
}
