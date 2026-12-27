#if defined(ZLDSP_FFT_KERNELS_128_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef ZLDSP_FFT_KERNELS_128_HPP_
#undef ZLDSP_FFT_KERNELS_128_HPP_
#else
#define ZLDSP_FFT_KERNELS_128_HPP_
#endif

#include <cstddef>

#include <hwy/highway.h>

#include "../common/structure.hpp"

HWY_BEFORE_NAMESPACE();

namespace zldsp::fft::HWY_NAMESPACE::common {
    // SSE2, SSSE3 and SSE4 share the 128-bit schedule and the portable kernel defaults.
    struct Kernels128 {
        static constexpr bool kCompactMacroTwiddles = false;
        static constexpr bool kStreamRadix8 = false;
        static constexpr bool kPairedRadix4Layout = false;
        static constexpr bool kLaneLocalAoS = false;
        static constexpr bool kSplitOrder5Bins = false;
        static constexpr bool kRuntimeTransposeStride = false;
        static constexpr bool kFixedHybridTranspose = false;
        static constexpr bool kPairedStockhamRFFT = false;

        // store one component of the order-5 butterfly for two-lane vectors
        template <typename D, typename F, typename V>
        static HWY_INLINE void ZLDSP_FFT_VECTORCALL
        store_order5_bins(D d, F* out, const size_t index, V z00, V z01, V z02, V z03,
                          V z10, V z11, V z12, V z13) noexcept {
            static_assert(hn::MaxLanes(d) == 2);
            const auto lower0 = hn::InterleaveLower(d, z00, z10);
            const auto upper0 = hn::InterleaveUpper(d, z00, z10);
            const auto lower1 = hn::InterleaveLower(d, z01, z11);
            const auto upper1 = hn::InterleaveUpper(d, z01, z11);
            const auto lower2 = hn::InterleaveLower(d, z02, z12);
            const auto upper2 = hn::InterleaveUpper(d, z02, z12);
            const auto lower3 = hn::InterleaveLower(d, z03, z13);
            const auto upper3 = hn::InterleaveUpper(d, z03, z13);
            hn::StoreInterleaved4(lower0, lower1, lower2, lower3, d, out + index * 8);
            hn::StoreInterleaved4(upper0, upper1, upper2, upper3, d, out + index * 8 + 8);
        }

        /**
         * reverse SIMD lanes for mirrored RFFT bin blocks
         * @tparam D
         * @tparam V
         * @param d
         * @param x
         * @return lane-reversed vector
         */
        template <typename D, typename V>
        static HWY_INLINE V ZLDSP_FFT_VECTORCALL reverse_rfft_bins(D d, V x) noexcept {
            return hn::Reverse(d, x);
        }

        /**
         * store one complex vector in the Stockham last pass
         * @tparam is_forward
         * @tparam D
         * @tparam Ptr
         * @tparam V
         * @param d
         * @param out
         * @param r
         * @param i
         */
        template <bool is_forward, typename D, typename Ptr, typename V>
        static HWY_INLINE void ZLDSP_FFT_VECTORCALL store_last_pass(D d, Ptr out, const V r, const V i) noexcept {
            store_complex<is_forward>(d, out, r, i);
        }

        /**
         * transpose a 4x4 real/imaginary tile and immediately write AoS columns
         * @tparam is_forward
         * @tparam D
         * @tparam F
         * @tparam OutPtr
         * @param d
         * @param in_r
         * @param in_i
         * @param out
         * @param in_stride
         * @param out_stride
         */
        template <bool is_forward, typename D, typename F, typename OutPtr>
        static HWY_INLINE void transpose_store_4x4_aos(D d, const F* HWY_RESTRICT in_r,
                                                       const F* HWY_RESTRICT in_i, OutPtr out,
                                                       const size_t in_stride, const size_t out_stride) noexcept {
            const auto rr0 = hn::Load(d, in_r);
            const auto rr1 = hn::Load(d, in_r + in_stride);
            const auto rr2 = hn::Load(d, in_r + 2 * in_stride);
            const auto rr3 = hn::Load(d, in_r + 3 * in_stride);
            hn::Vec<D> r0, r1, r2, r3;
            transpose_4x4(d, rr0, rr1, rr2, rr3, r0, r1, r2, r3);

            const auto ii0 = hn::Load(d, in_i);
            const auto ii1 = hn::Load(d, in_i + in_stride);
            const auto ii2 = hn::Load(d, in_i + 2 * in_stride);
            const auto ii3 = hn::Load(d, in_i + 3 * in_stride);
            hn::Vec<D> i0, i1, i2, i3;
            transpose_4x4(d, ii0, ii1, ii2, ii3, i0, i1, i2, i3);

            common::store_complex<is_forward>(d, out, r0, i0);
            common::store_complex<is_forward>(d, out.advance_complex(out_stride), r1, i1);
            common::store_complex<is_forward>(d, out.advance_complex(2 * out_stride), r2, i2);
            common::store_complex<is_forward>(d, out.advance_complex(3 * out_stride), r3, i3);
        }

        /**
         * combine and transpose one radix-8 component for 128-bit vectors
         * @tparam D
         * @tparam F
         * @param d
         * @param out
         * @param y00
         * @param y01
         * @param y02
         * @param y03
         * @param y10
         * @param y11
         * @param y12
         * @param y13
         */
        template <typename D, typename F>
        static HWY_INLINE void ZLDSP_FFT_VECTORCALL
        store_radix8_component(D d, F* HWY_RESTRICT out,
                               hn::Vec<D> y00, hn::Vec<D> y01, hn::Vec<D> y02, hn::Vec<D> y03,
                               hn::Vec<D> y10, hn::Vec<D> y11, hn::Vec<D> y12, hn::Vec<D> y13) noexcept {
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
                transpose_store(out + 8 * lanes, 2 * lanes,
                                upper(y00, y10), upper(y01, y11), upper(y02, y12), upper(y03, y13));
            }
        }
    };
}

HWY_AFTER_NAMESPACE();

#endif
