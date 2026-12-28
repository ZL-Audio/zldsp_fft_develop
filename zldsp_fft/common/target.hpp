#if defined(ZLDSP_FFT_COMMON_TARGET_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef ZLDSP_FFT_COMMON_TARGET_HPP_
#undef ZLDSP_FFT_COMMON_TARGET_HPP_
#else
#define ZLDSP_FFT_COMMON_TARGET_HPP_
#endif

#include <hwy/highway.h>

// include every schedule on each pass to keep the Highway target guards in sync
#include "../kernels/kernels128_16.hpp"
#include "../kernels/kernels128_32.hpp"
#include "../kernels/kernels256_16.hpp"

namespace zldsp::fft::HWY_NAMESPACE::common {
#if HWY_MAX_BYTES == 32
    namespace kernels = kernels256_16;
#elif HWY_TARGET_IS_NEON
    namespace kernels = kernels128_32;
#else
    namespace kernels = kernels128_16;
#endif
}

#endif
