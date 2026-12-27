#if defined(ZLDSP_FFT_KERNELS_256_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef ZLDSP_FFT_KERNELS_256_HPP_
#undef ZLDSP_FFT_KERNELS_256_HPP_
#else
#define ZLDSP_FFT_KERNELS_256_HPP_
#endif

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <hwy/highway.h>

#include "../common/twiddle_constants.hpp"
#include "simd128.hpp"

HWY_BEFORE_NAMESPACE();

namespace zldsp::fft::HWY_NAMESPACE::common {
    /**
     * schedule 256-bit kernels for 16 vector registers, using lane-local layouts on AVX2
     */
    struct Kernels256 : Kernels128 {
        static constexpr bool kAVX2 = HWY_TARGET == HWY_AVX2;
        static constexpr bool kCompactMacroTwiddles = true;
        static constexpr bool kStreamRadix8 = true;
        static constexpr bool kPairedRadix4Layout = kAVX2;
        static constexpr bool kLaneLocalAoS = kAVX2;
        static constexpr bool kFixedHybridTranspose = kAVX2;

        /**
         * unpack each 128-bit half independently and defer reordering to the stores
         * @tparam is_forward false to swap components on input
         * @tparam D vector tag type
         * @tparam Ptr interleaved input view
         * @tparam V vector type
         * @param d vector tag
         * @param in first sample of the block
         * @param real receives the real vector in kernel order
         * @param imag receives the imaginary vector in kernel order
         */
        template <bool is_forward, typename D, typename Ptr, typename V>
        static HWY_INLINE void load_lane_local_aos(D d, Ptr in, V& real, V& imag) noexcept {
            static_assert(D{}.MaxBytes() == 32);
            auto& r = is_forward ? real : imag;
            auto& i = is_forward ? imag : real;
            const auto a = hn::LoadU(d, in.interleaved);
            const auto b = hn::LoadU(d, in.interleaved + hn::MaxLanes(d));
            const auto lo = hn::InterleaveLower(d, a, b);
            const auto hi = hn::InterleaveUpper(d, a, b);
            if constexpr (hn::MaxLanes(d) == 8) {
                r = hn::InterleaveLower(d, lo, hi);
                i = hn::InterleaveUpper(d, lo, hi);
            } else {
                r = lo;
                i = hi;
            }
        }

        /**
         * store the last pass without crossing 128-bit halves for interleaved AVX2 doubles
         * @tparam is_forward false to swap components on output
         * @tparam D vector tag type
         * @tparam Ptr interleaved or split output view
         * @tparam V vector type
         * @param d vector tag
         * @param out first complex output in the block
         * @param r real vector from the kernel
         * @param i imaginary vector from the kernel
         */
        template <bool is_forward, typename D, typename Ptr, typename V>
        static HWY_INLINE void ZLDSP_FFT_VECTORCALL store_last_pass(D d, Ptr out, const V r, const V i) noexcept {
            if constexpr (kAVX2 && std::is_same_v<Ptr, AoSPtr<double>>) {
                static_assert(hn::MaxLanes(d) == 4);
                const auto first = is_forward ? r : i;
                const auto second = is_forward ? i : r;
                const auto even = hn::InterleaveLower(d, first, second);
                const auto odd = hn::InterleaveUpper(d, first, second);

                const hn::Half<D> dh;
                hn::StoreU(hn::LowerHalf(dh, even), dh, out.interleaved);
                hn::StoreU(hn::LowerHalf(dh, odd), dh, out.interleaved + 2);
                hn::StoreU(hn::UpperHalf(dh, even), dh, out.interleaved + 4);
                hn::StoreU(hn::UpperHalf(dh, odd), dh, out.interleaved + 6);
            } else {
                Kernels128::store_last_pass<is_forward>(d, out, r, i);
            }
        }

        /**
         * transpose a 4x4 split tile, interleaving pairs of rows for AVX2 doubles
         * @tparam is_forward false to swap components on output
         * @tparam D vector tag type
         * @tparam F scalar type
         * @tparam OutPtr interleaved output view
         * @param d vector tag
         * @param in_r first row of the real input plane
         * @param in_i first row of the imaginary input plane
         * @param out first output column
         * @param in_stride input row stride in scalar elements
         * @param out_stride output column stride in complex samples
         */
        template <bool is_forward, typename D, typename F, typename OutPtr>
        static HWY_INLINE void transpose_store_4x4_aos(D d, const F* HWY_RESTRICT in_r, const F* HWY_RESTRICT in_i,
                                                       OutPtr out, const size_t in_stride,
                                                       const size_t out_stride) noexcept {
            if constexpr (kAVX2 && std::is_same_v<F, double>) {
                static_assert(hn::MaxLanes(d) == 4);
                const F* const real = is_forward ? in_r : in_i;
                const F* const imag = is_forward ? in_i : in_r;
                const size_t column_stride = OutPtr::get_complex_offset(out_stride);

                const auto store_row_pair = [&](const size_t row) HWY_ATTR {
                    const auto r0 = hn::Load(d, real + row * in_stride);
                    const auto i0 = hn::Load(d, imag + row * in_stride);
                    const auto r1 = hn::Load(d, real + (row + 1) * in_stride);
                    const auto i1 = hn::Load(d, imag + (row + 1) * in_stride);

                    const auto even0 = hn::InterleaveLower(d, r0, i0);
                    const auto odd0 = hn::InterleaveUpper(d, r0, i0);
                    const auto even1 = hn::InterleaveLower(d, r1, i1);
                    const auto odd1 = hn::InterleaveUpper(d, r1, i1);

                    F* const dest = out.interleaved + OutPtr::get_complex_offset(row);
                    hn::StoreU(hn::ConcatLowerLower(d, even1, even0), d, dest);
                    hn::StoreU(hn::ConcatLowerLower(d, odd1, odd0), d, dest + column_stride);
                    hn::StoreU(hn::ConcatUpperUpper(d, even1, even0), d, dest + 2 * column_stride);
                    hn::StoreU(hn::ConcatUpperUpper(d, odd1, odd0), d, dest + 3 * column_stride);
                };
                store_row_pair(0);
                store_row_pair(2);
            } else {
                Kernels128::transpose_store_4x4_aos<is_forward>(d, in_r, in_i, out, in_stride, out_stride);
            }
        }

        /**
         * finish one of the streamed 256-bit radix-8 transposes
         * @tparam D vector tag type
         * @tparam F scalar type
         * @param d vector tag
         * @param out_shift aligned start of the AoSoA output block
         * @param t0 interleaved sums for bins 0 and 1
         * @param t1 interleaved sums for bins 2 and 3
         * @param t2 interleaved differences for bins 0 and 1
         * @param t3 interleaved differences for bins 2 and 3
         * @param out_offset0 scalar offset of output vector 0
         * @param out_offset1 scalar offset of output vector 1
         * @param out_offset2 scalar offset of output vector 2
         * @param out_offset3 scalar offset of output vector 3
         */
        template <typename D, typename F>
        static HWY_INLINE void ZLDSP_FFT_VECTORCALL store_radix8_transpose(D d, F* HWY_RESTRICT out_shift,
                                                                           hn::Vec<D> t0, hn::Vec<D> t1, hn::Vec<D> t2,
                                                                           hn::Vec<D> t3, const size_t out_offset0,
                                                                           const size_t out_offset1,
                                                                           const size_t out_offset2,
                                                                           const size_t out_offset3) noexcept {
            static constexpr size_t vector_bytes = D{}.MaxBytes();
            static_assert(vector_bytes == 32, "radix-8 streamed transpose requires 256-bit vectors");
            if constexpr (sizeof(F) == 8) {
                hn::Store(hn::ConcatLowerLower(d, t1, t0), d, out_shift + out_offset0);
                hn::Store(hn::ConcatUpperUpper(d, t1, t0), d, out_shift + out_offset2);
                hn::Store(hn::ConcatLowerLower(d, t3, t2), d, out_shift + out_offset1);
                hn::Store(hn::ConcatUpperUpper(d, t3, t2), d, out_shift + out_offset3);
            } else {
                static_assert(sizeof(F) == 4);
                const hn::Repartition<uint64_t, D> d64;
                const auto sum01 = hn::BitCast(d64, t0);
                const auto sum23 = hn::BitCast(d64, t1);
                const auto diff01 = hn::BitCast(d64, t2);
                const auto diff23 = hn::BitCast(d64, t3);

                const auto sums0 = hn::BitCast(d, hn::InterleaveLower(d64, sum01, sum23));
                const auto diffs0 = hn::BitCast(d, hn::InterleaveLower(d64, diff01, diff23));
                hn::Store(hn::ConcatLowerLower(d, diffs0, sums0), d, out_shift + out_offset0);
                hn::Store(hn::ConcatUpperUpper(d, diffs0, sums0), d, out_shift + out_offset2);

                const auto sums1 = hn::BitCast(d, hn::InterleaveUpper(d64, sum01, sum23));
                const auto diffs1 = hn::BitCast(d, hn::InterleaveUpper(d64, diff01, diff23));
                hn::Store(hn::ConcatLowerLower(d, diffs1, sums1), d, out_shift + out_offset1);
                hn::Store(hn::ConcatUpperUpper(d, diffs1, sums1), d, out_shift + out_offset3);
            }
        }

        /**
         * combine one radix-8 component and transpose it a frequency pair at a time
         * @tparam local_aos exchange the middle two blocks to undo the lane-local input unpack
         * @tparam D vector tag type
         * @tparam F scalar type
         * @param d vector tag
         * @param out_shift aligned start of the AoSoA output block
         * @param y00 even butterfly bin 0
         * @param y01 even butterfly bin 1
         * @param y02 even butterfly bin 2
         * @param y03 even butterfly bin 3
         * @param y10 rotated odd butterfly bin 0
         * @param y11 rotated odd butterfly bin 1
         * @param y12 rotated odd butterfly bin 2
         * @param y13 rotated odd butterfly bin 3
         * @param component_offset zero for real values or one vector length for imaginary values
         */
        template <bool local_aos, typename D, typename F>
        static HWY_INLINE void ZLDSP_FFT_VECTORCALL store_radix8_first_pass_component(
            D d, F* HWY_RESTRICT out_shift, hn::Vec<D> y00, hn::Vec<D> y01, hn::Vec<D> y02, hn::Vec<D> y03,
            hn::Vec<D> y10, hn::Vec<D> y11, hn::Vec<D> y12, hn::Vec<D> y13, const size_t component_offset) noexcept {
            static constexpr size_t lanes = hn::MaxLanes(d);

            using V = hn::Vec<D>;
            const auto interleave_pair = [&](V even0, V even1, V odd0, V odd1, V& sum_lo, V& sum_hi, V& diff_lo,
                                             V& diff_hi) HWY_ATTR {
                if constexpr (lanes == 8) {
                    // start separate 4x4 transposes for the sums and differences in each 128-bit half
                    const auto sum0 = hn::Add(even0, odd0);
                    const auto sum1 = hn::Add(even1, odd1);
                    sum_lo = hn::InterleaveLower(d, sum0, sum1);
                    sum_hi = hn::InterleaveUpper(d, sum0, sum1);

                    const auto diff0 = hn::Sub(even0, odd0);
                    const auto diff1 = hn::Sub(even1, odd1);
                    diff_lo = hn::InterleaveLower(d, diff0, diff1);
                    diff_hi = hn::InterleaveUpper(d, diff0, diff1);
                } else {
                    const auto sum0 = hn::Add(even0, odd0);
                    const auto diff0 = hn::Sub(even0, odd0);
                    const auto lower0 = hn::InterleaveLower(d, sum0, diff0);
                    const auto upper0 = hn::InterleaveUpper(d, sum0, diff0);

                    const auto sum1 = hn::Add(even1, odd1);
                    const auto diff1 = hn::Sub(even1, odd1);
                    const auto lower1 = hn::InterleaveLower(d, sum1, diff1);
                    const auto upper1 = hn::InterleaveUpper(d, sum1, diff1);

                    sum_lo = hn::InterleaveLower(d, lower0, lower1);
                    diff_lo = hn::InterleaveUpper(d, lower0, lower1);
                    sum_hi = hn::InterleaveLower(d, upper0, upper1);
                    diff_hi = hn::InterleaveUpper(d, upper0, upper1);
                }
            };

            V sum01_lo, sum01_hi, diff01_lo, diff01_hi;
            interleave_pair(y00, y01, y10, y11, sum01_lo, sum01_hi, diff01_lo, diff01_hi);
            V sum23_lo, sum23_hi, diff23_lo, diff23_hi;
            interleave_pair(y02, y03, y12, y13, sum23_lo, sum23_hi, diff23_lo, diff23_hi);

            static constexpr size_t upper_half = (local_aos ? 4 : 8) * lanes;
            static constexpr size_t second_pair = (local_aos ? 8 : 4) * lanes;
            store_radix8_transpose(d, out_shift, sum01_lo, sum23_lo, diff01_lo, diff23_lo, component_offset,
                                   component_offset + 2 * lanes, component_offset + upper_half,
                                   component_offset + upper_half + 2 * lanes);
            store_radix8_transpose(d, out_shift, sum01_hi, sum23_hi, diff01_hi, diff23_hi,
                                   component_offset + second_pair, component_offset + second_pair + 2 * lanes,
                                   component_offset + 12 * lanes, component_offset + 14 * lanes);
        }

        /**
         * stream the first radix-8 pass through two four-point butterflies
         * @tparam local_aos keep the lane-local AoS unpack order until the stores
         * @tparam D vector tag type
         * @tparam Load input callback type
         * @tparam F scalar type
         * @param d vector tag
         * @param load loads real and imaginary vectors at a scalar offset
         * @param out_shift aligned start of the AoSoA output block
         * @param in_offset1 scalar offset of input arm 1
         * @param in_offset2 scalar offset of input arm 2
         * @param in_offset3 scalar offset of input arm 3
         * @param in_offset4 scalar offset of input arm 4
         * @param in_offset5 scalar offset of input arm 5
         * @param in_offset6 scalar offset of input arm 6
         * @param in_offset7 scalar offset of input arm 7
         */
        template <bool local_aos, typename D, typename Load, typename F>
        static HWY_INLINE void radix8_first_pass(D d, Load&& load, F* HWY_RESTRICT out_shift, const size_t in_offset1,
                                                 const size_t in_offset2, const size_t in_offset3,
                                                 const size_t in_offset4, const size_t in_offset5,
                                                 const size_t in_offset6, const size_t in_offset7) noexcept {
            static constexpr size_t lanes = hn::MaxLanes(d);
            static constexpr F kInvSqrt2 = static_cast<F>(detail::twiddle::kInvSqrt2);
            const auto inv_sqrt2 = hn::Set(d, kInvSqrt2);

            struct Butterfly {
                hn::Vec<D> r0, r1, r2, r3;
                hn::Vec<D> i0, i1, i2, i3;
            };
            const auto compute_even = [&]() HWY_ATTR {
                hn::Vec<D> a_r, a_i, b_r, b_i;
                load(0, a_r, a_i);
                load(in_offset4, b_r, b_i);
                const auto t0_r = hn::Add(a_r, b_r);
                const auto t0_i = hn::Add(a_i, b_i);
                const auto t1_r = hn::Sub(a_r, b_r);
                const auto t1_i = hn::Sub(a_i, b_i);

                load(in_offset2, a_r, a_i);
                load(in_offset6, b_r, b_i);
                const auto t2_r = hn::Add(a_r, b_r);
                const auto t2_i = hn::Add(a_i, b_i);
                const auto t3_r = hn::Sub(a_r, b_r);
                const auto t3_i = hn::Sub(a_i, b_i);

                Butterfly y;
                y.r0 = hn::Add(t0_r, t2_r);
                y.r1 = hn::Add(t1_r, t3_i);
                y.r2 = hn::Sub(t0_r, t2_r);
                y.r3 = hn::Sub(t1_r, t3_i);
                y.i0 = hn::Add(t0_i, t2_i);
                y.i1 = hn::Sub(t1_i, t3_r);
                y.i2 = hn::Sub(t0_i, t2_i);
                y.i3 = hn::Add(t1_i, t3_r);
                return y;
            };

            const auto compute_odd = [&]() HWY_ATTR {
                hn::Vec<D> a_r, a_i, b_r, b_i;
                load(in_offset1, a_r, a_i);
                load(in_offset5, b_r, b_i);
                const auto u0_r = hn::Add(a_r, b_r);
                const auto u0_i = hn::Add(a_i, b_i);
                const auto u1_r = hn::Sub(a_r, b_r);
                const auto u1_i = hn::Sub(a_i, b_i);

                load(in_offset3, a_r, a_i);
                load(in_offset7, b_r, b_i);
                const auto u2_r = hn::Add(a_r, b_r);
                const auto u2_i = hn::Add(a_i, b_i);
                const auto u3_r = hn::Sub(a_r, b_r);
                const auto u3_i = hn::Sub(a_i, b_i);

                Butterfly y;
                y.r0 = hn::Add(u0_r, u2_r);
                y.i0 = hn::Add(u0_i, u2_i);
                const auto raw1_r = hn::Add(u1_r, u3_i);
                const auto raw1_i = hn::Sub(u1_i, u3_r);
                y.r1 = hn::Mul(hn::Add(raw1_r, raw1_i), inv_sqrt2);
                y.i1 = hn::Mul(hn::Sub(raw1_i, raw1_r), inv_sqrt2);
                y.r2 = hn::Sub(u0_i, u2_i);
                y.i2 = hn::Neg(hn::Sub(u0_r, u2_r));
                const auto raw3_r = hn::Sub(u1_r, u3_i);
                const auto raw3_i = hn::Add(u1_i, u3_r);
                y.r3 = hn::Mul(hn::Sub(raw3_i, raw3_r), inv_sqrt2);
                y.i3 = hn::Mul(hn::Neg(hn::Add(raw3_r, raw3_i)), inv_sqrt2);
                return y;
            };

            // save one imaginary component while computing the second butterfly
            // computing the odd arm first for AVX2 floats keeps fewer vectors live across real stores
            static constexpr bool odd_first = kAVX2 && std::is_same_v<F, float>;
            auto first = odd_first ? compute_odd() : compute_even();
            HWY_ALIGN F first_imag[4 * lanes];
            hn::Store(first.i0, d, first_imag);
            hn::Store(first.i1, d, first_imag + lanes);
            hn::Store(first.i2, d, first_imag + 2 * lanes);
            hn::Store(first.i3, d, first_imag + 3 * lanes);
            HWY_FENCE;

            const auto second = odd_first ? compute_even() : compute_odd();
            const auto& even = odd_first ? second : first;
            const auto& odd = odd_first ? first : second;

            store_radix8_first_pass_component<local_aos>(d, out_shift, even.r0, even.r1, even.r2, even.r3, odd.r0,
                                                         odd.r1, odd.r2, odd.r3, 0);

            first.i0 = hn::Load(d, first_imag);
            first.i1 = hn::Load(d, first_imag + lanes);
            first.i2 = hn::Load(d, first_imag + 2 * lanes);
            first.i3 = hn::Load(d, first_imag + 3 * lanes);
            store_radix8_first_pass_component<local_aos>(d, out_shift, even.i0, even.i1, even.i2, even.i3, odd.i0,
                                                         odd.i1, odd.i2, odd.i3, lanes);
        }
    };
}

HWY_AFTER_NAMESPACE();

#endif
