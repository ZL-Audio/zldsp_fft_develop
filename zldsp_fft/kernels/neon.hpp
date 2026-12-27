#if defined(ZLDSP_FFT_KERNELS_NEON_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef ZLDSP_FFT_KERNELS_NEON_HPP_
#undef ZLDSP_FFT_KERNELS_NEON_HPP_
#else
#define ZLDSP_FFT_KERNELS_NEON_HPP_
#endif

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <hwy/highway.h>

#include "simd128.hpp"

HWY_BEFORE_NAMESPACE();

namespace zldsp::fft::HWY_NAMESPACE::common {
    /**
     * specialize the 128-bit schedule for AArch64 NEON with 32 vector registers
     */
    struct KernelsNEON : Kernels128 {
        static constexpr bool kSplitOrder5Bins = true;
        static constexpr bool kRuntimeTransposeStride = true;
        static constexpr bool kPairedStockhamRFFT = true;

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
        static HWY_INLINE void ZLDSP_FFT_VECTORCALL store_order5_bins(D d, F* out, const size_t index, V z00, V z01,
                                                                      V z02, V z03, V z10, V z11, V z12,
                                                                      V z13) noexcept {
            static_assert(hn::MaxLanes(d) == 2);
            hn::StoreInterleaved4(z00, z01, z02, z03, d, out + index * 4);
            hn::StoreInterleaved4(z10, z11, z12, z13, d, out + index * 4 + 16);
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
        static HWY_INLINE V ZLDSP_FFT_VECTORCALL reverse_rfft_bins(D d, V x) noexcept {
            if constexpr (std::is_same_v<hn::TFromD<D>, float> && hn::MaxLanes(d) == 4) {
                const hn::Repartition<std::uint8_t, D> bytes;
                alignas(16) static constexpr std::uint8_t order[] = {12, 13, 14, 15, 8, 9, 10, 11,
                                                                     4,  5,  6,  7,  0, 1, 2,  3};
                return hn::BitCast(d, hn::TableLookupBytes(hn::BitCast(bytes, x), hn::Load(bytes, order)));
            } else {
                return Kernels128::reverse_rfft_bins(d, x);
            }
        }
    };
}

HWY_AFTER_NAMESPACE();

#endif
