#if defined(ZLDSP_FFT_KERNELS_SHARED128_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef ZLDSP_FFT_KERNELS_SHARED128_HPP_
#undef ZLDSP_FFT_KERNELS_SHARED128_HPP_
#else
#define ZLDSP_FFT_KERNELS_SHARED128_HPP_
#endif

#include <cstddef>

#include <hwy/highway.h>

#include "shared.hpp"

HWY_BEFORE_NAMESPACE();

/**
 * first-pass kernels shared by both 128-bit schedules
 */
namespace zldsp::fft::HWY_NAMESPACE::common::shared128 {
    /**
     * keep input samples in natural order for 128-bit vectors
     * @tparam F scalar type
     * @tparam Ptr input view type
     */
    template <typename F, typename Ptr>
    inline constexpr bool kUseLaneLocalAoS = false;

    /**
     * load the first pass in the lane order expected by its stores
     * @tparam is_forward false to exchange real and imaginary components
     * @tparam D vector tag type
     * @tparam Ptr input view type
     * @tparam V vector type
     * @param d vector tag
     * @param in first input sample
     * @param real receives the real vector in kernel order
     * @param imag receives the imaginary vector in kernel order
     */
    template <bool is_forward, typename D, typename Ptr, typename V>
    HWY_INLINE void load_first_pass_complex(D d, Ptr in, V& real, V& imag) noexcept {
        load_complex<is_forward>(d, in, real, imag);
    }

    /**
     * load radix-4 inputs in the order consumed by the width-4 pass
     * @tparam is_forward false to exchange real and imaginary components
     * @tparam layout output layout of the first pass
     * @tparam D vector tag type
     * @tparam Ptr input view type
     * @tparam V vector type
     * @param d vector tag
     * @param in first input sample
     * @param real receives the real vector in kernel order
     * @param imag receives the imaginary vector in kernel order
     */
    template <bool is_forward, Radix4Layout layout, typename D, typename Ptr, typename V>
    HWY_INLINE void load_radix4_input(D d, Ptr in, V& real, V& imag) noexcept {
        static_assert(layout == Radix4Layout::kNatural);
        load_complex<is_forward>(d, in, real, imag);
    }

    /**
     * select the first-pass layout for a fixed radix-4 kernel
     * @tparam order even CFFT order of at least 6
     * @tparam F scalar type
     * @tparam InPtr first-pass input type
     * @return spacing between butterflies packed into one vector
     */
    template <size_t order, typename F, typename InPtr>
    [[nodiscard]] inline constexpr Radix4Layout fixed_radix4_layout() noexcept {
        static_assert(order >= 6 && order % 2 == 0);
        return Radix4Layout::kNatural;
    }

    /**
     * combine and transpose one radix-8 component for 128-bit vectors
     * @tparam D vector tag type
     * @tparam F scalar type
     * @param d vector tag
     * @param out aligned location of the first component vector
     * @param y00 even butterfly bin 0
     * @param y01 even butterfly bin 1
     * @param y02 even butterfly bin 2
     * @param y03 even butterfly bin 3
     * @param y10 rotated odd butterfly bin 0
     * @param y11 rotated odd butterfly bin 1
     * @param y12 rotated odd butterfly bin 2
     * @param y13 rotated odd butterfly bin 3
     */
    template <typename D, typename F>
    HWY_INLINE void ZLDSP_FFT_VECTORCALL store_radix8_component(D d, F* HWY_RESTRICT out, hn::Vec<D> y00,
                                                                hn::Vec<D> y01, hn::Vec<D> y02, hn::Vec<D> y03,
                                                                hn::Vec<D> y10, hn::Vec<D> y11, hn::Vec<D> y12,
                                                                hn::Vec<D> y13) noexcept {
        static_assert(D{}.MaxBytes() == 16);
        static constexpr size_t lanes = hn::MaxLanes(d);
        using V = hn::Vec<D>;
        const auto transpose_store = [&](F* base, const size_t stride, V v0, V v1, V v2, V v3) HWY_ATTR {
            V r0, r1, r2, r3;
            transpose_4x4(d, v0, v1, v2, v3, r0, r1, r2, r3);
            hn::Store(r0, d, base);
            hn::Store(r1, d, base + stride);
            hn::Store(r2, d, base + 2 * stride);
            hn::Store(r3, d, base + 3 * stride);
        };

        if constexpr (lanes == 4) {
            const auto sum0 = hn::Add(y00, y10);
            const auto sum1 = hn::Add(y01, y11);
            const auto sum2 = hn::Add(y02, y12);
            const auto sum3 = hn::Add(y03, y13);
            const auto diff0 = hn::Sub(y00, y10);
            const auto diff1 = hn::Sub(y01, y11);
            const auto diff2 = hn::Sub(y02, y12);
            const auto diff3 = hn::Sub(y03, y13);

            transpose_store(out, 4 * lanes, sum0, sum1, sum2, sum3);
            transpose_store(out + 2 * lanes, 4 * lanes, diff0, diff1, diff2, diff3);
        } else {
            const auto lower = [&](V a, V b) HWY_ATTR {
                return hn::InterleaveLower(d, hn::Add(a, b), hn::Sub(a, b));
            };
            const auto upper = [&](V a, V b) HWY_ATTR {
                return hn::InterleaveUpper(d, hn::Add(a, b), hn::Sub(a, b));
            };
            transpose_store(out, 2 * lanes, lower(y00, y10), lower(y01, y11), lower(y02, y12), lower(y03, y13));
            transpose_store(out + 8 * lanes, 2 * lanes, upper(y00, y10), upper(y01, y11), upper(y02, y12),
                            upper(y03, y13));
        }
    }
}

HWY_AFTER_NAMESPACE();

#endif
