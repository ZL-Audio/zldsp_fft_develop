#if defined(ZLDSP_FFT_KERNELS_128_16_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef ZLDSP_FFT_KERNELS_128_16_HPP_
#undef ZLDSP_FFT_KERNELS_128_16_HPP_
#else
#define ZLDSP_FFT_KERNELS_128_16_HPP_
#endif

#include "shared128.hpp"

/**
 * general 128-bit schedule for 16 vector registers
 */
namespace zldsp::fft::HWY_NAMESPACE::common::kernels128_16 {
    inline constexpr bool kCompactMacroTwiddles = false;
    inline constexpr bool kFixedHybridTranspose = false;
    inline constexpr bool kPairedStockhamRFFT = false;

    using shared::kOrder5Stride;
    using shared::reverse_rfft_bins;
    using shared::rfft_transpose_columns;
    using shared::store_last_pass;
    using shared::store_order5_bins;
    using shared::transpose_store_4x4_aos;
    using shared128::fixed_radix4_layout;
    using shared128::kUseLaneLocalAoS;
    using shared128::load_first_pass_complex;
    using shared128::load_radix4_input;
    using shared128::store_radix8_component;
}

#endif
