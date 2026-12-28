#if defined(ZLDSP_FFT_KERNELS_128_32_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef ZLDSP_FFT_KERNELS_128_32_HPP_
#undef ZLDSP_FFT_KERNELS_128_32_HPP_
#else
#define ZLDSP_FFT_KERNELS_128_32_HPP_
#endif

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <hwy/highway.h>

#include "shared128.hpp"

HWY_BEFORE_NAMESPACE();

/**
 * 128-bit schedule for 32 vector registers (NEON)
 */
namespace zldsp::fft::HWY_NAMESPACE::common::kernels128_32 {
    inline constexpr bool kCompactMacroTwiddles = false;
    inline constexpr bool kFixedHybridTranspose = false;
    inline constexpr bool kPairedStockhamRFFT = true;

    using shared::store_last_pass;
    using shared::transpose_store_4x4_aos;
    using shared128::fixed_radix4_layout;
    using shared128::kUseLaneLocalAoS;
    using shared128::load_first_pass_complex;
    using shared128::load_radix4_input;
    using shared128::store_radix8_component;

    /**
     * keep the outer stride dynamic to limit prefetching by Apple Clang
     * @param columns width computed from the leaf order
     * @param runtime_columns equivalent width obtained from the plan at runtime
     * @return number of columns before row padding
     */
    [[nodiscard]] inline constexpr size_t rfft_transpose_columns([[maybe_unused]] const size_t columns,
                                                                 const size_t runtime_columns) noexcept {
        return runtime_columns;
    }

    /**
     * row stride within each block of the 32-point CFFT component buffer
     * @tparam F scalar type
     */
    template <typename F>
    inline constexpr size_t kOrder5Stride = hn::MaxLanes(hn::ScalableTag<F>()) == 2 ? 4 : 8;

    /**
     * store bins 0 through 3 and 4 through 7 in separate 4x4 blocks
     * @tparam D two-lane vector tag type
     * @tparam F scalar type
     * @tparam V vector type
     * @param d vector tag
     * @param out component buffer for all four rows
     * @param index first row of the pair
     * @param z00 bin 0 of both rows
     * @param z01 bin 1 of both rows
     * @param z02 bin 2 of both rows
     * @param z03 bin 3 of both rows
     * @param z10 bin 4 of both rows
     * @param z11 bin 5 of both rows
     * @param z12 bin 6 of both rows
     * @param z13 bin 7 of both rows
     */
    template <typename D, typename F, typename V>
    HWY_INLINE void ZLDSP_FFT_VECTORCALL store_order5_bins(D d, F* out, const size_t index, V z00, V z01, V z02, V z03,
                                                           V z10, V z11, V z12, V z13) noexcept {
        static_assert(hn::MaxLanes(d) == 2);
        hn::StoreInterleaved4(z00, z01, z02, z03, d, out + index * kOrder5Stride<F>);
        hn::StoreInterleaved4(z10, z11, z12, z13, d, out + (index + 4) * kOrder5Stride<F>);
    }

    /**
     * reverse mirrored RFFT bins using one table lookup for four floats
     * @tparam D vector tag type
     * @tparam V vector type
     * @param d vector tag
     * @param x block of bins in one component
     * @return vector in reverse bin order
     */
    template <typename D, typename V>
    HWY_INLINE V ZLDSP_FFT_VECTORCALL reverse_rfft_bins(D d, V x) noexcept {
        if constexpr (std::is_same_v<hn::TFromD<D>, float> && hn::MaxLanes(d) == 4) {
            const hn::Repartition<std::uint8_t, D> bytes;
            alignas(16) static constexpr std::uint8_t order[] = {12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3};
            return hn::BitCast(d, hn::TableLookupBytes(hn::BitCast(bytes, x), hn::Load(bytes, order)));
        } else {
            return shared::reverse_rfft_bins(d, x);
        }
    }
}

HWY_AFTER_NAMESPACE();

#endif
