#if defined(ZLDSP_FFT_KERNELS_256_16_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef ZLDSP_FFT_KERNELS_256_16_HPP_
#undef ZLDSP_FFT_KERNELS_256_16_HPP_
#else
#define ZLDSP_FFT_KERNELS_256_16_HPP_
#endif

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <hwy/highway.h>

#include "../common/twiddle_constants.hpp"
#include "shared.hpp"

HWY_BEFORE_NAMESPACE();

/**
 * general 256-bit schedule for 16 vector registers
 */
namespace zldsp::fft::HWY_NAMESPACE::common::kernels256_16 {
    inline constexpr bool kCompactMacroTwiddles = true;
    inline constexpr bool kFixedHybridTranspose = true;
    inline constexpr bool kPairedStockhamRFFT = false;

    using shared::kOrder5Stride;
    using shared::reverse_rfft_bins;
    using shared::rfft_transpose_columns;
    using shared::store_order5_bins;

    /**
     * allow a lane-local unpack when a later store or width-4 pass restores bin order
     * @tparam F scalar type
     * @tparam Ptr input view type
     */
    template <typename F, typename Ptr>
    inline constexpr bool kUseLaneLocalAoS = std::is_same_v<Ptr, AoSPtr<const F>>;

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
        if constexpr (std::is_same_v<F, float>) {
            // the lane-local AoS unpack pairs butterflies two positions apart
            if constexpr (kUseLaneLocalAoS<F, InPtr>) {
                return Radix4Layout::kPairedDistance2;
            } else if constexpr (order >= 8) {
                // order 6 has only two vectors per arm in the width-4 pass, too few for distance 4
                return Radix4Layout::kPairedDistance4;
            }
        }
        return Radix4Layout::kNatural;
    }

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
        if constexpr (kUseLaneLocalAoS<hn::TFromD<D>, Ptr>) {
            // unpack each 128-bit half independently and defer reordering to the stores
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
        } else {
            load_complex<is_forward>(d, in, real, imag);
        }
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
        if constexpr (layout == Radix4Layout::kPairedDistance2 || std::is_same_v<hn::TFromD<D>, double>) {
            load_first_pass_complex<is_forward>(d, in, real, imag);
        } else {
            load_complex<is_forward>(d, in, real, imag);
        }
    }

    /**
     * store interleaved doubles without crossing 128-bit halves in the last pass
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
    HWY_INLINE void ZLDSP_FFT_VECTORCALL store_last_pass(D d, Ptr out, const V r, const V i) noexcept {
        if constexpr (std::is_same_v<Ptr, AoSPtr<double>>) {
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
            shared::store_last_pass<is_forward>(d, out, r, i);
        }
    }

    /**
     * transpose a 4x4 split tile, interleaving pairs of rows for doubles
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
    HWY_INLINE void transpose_store_4x4_aos(D d, const F* HWY_RESTRICT in_r, const F* HWY_RESTRICT in_i, OutPtr out,
                                            const size_t in_stride, const size_t out_stride) noexcept {
        if constexpr (std::is_same_v<F, double>) {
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
            shared::transpose_store_4x4_aos<is_forward>(d, in_r, in_i, out, in_stride, out_stride);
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
    HWY_INLINE void ZLDSP_FFT_VECTORCALL store_radix8_transpose(D d, F* HWY_RESTRICT out_shift, hn::Vec<D> t0,
                                                                hn::Vec<D> t1, hn::Vec<D> t2, hn::Vec<D> t3,
                                                                const size_t out_offset0, const size_t out_offset1,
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
    HWY_INLINE void ZLDSP_FFT_VECTORCALL store_radix8_first_pass_component(
        D d, F* HWY_RESTRICT out_shift, hn::Vec<D> y00, hn::Vec<D> y01, hn::Vec<D> y02, hn::Vec<D> y03, hn::Vec<D> y10,
        hn::Vec<D> y11, hn::Vec<D> y12, hn::Vec<D> y13, const size_t component_offset) noexcept {
        static constexpr size_t lanes = hn::MaxLanes(d);

        using V = hn::Vec<D>;
        const auto interleave_bin_pair = [&](V even0, V even1, V odd0, V odd1, V& sum_lo, V& sum_hi, V& diff_lo,
                                             V& diff_hi) HWY_ATTR {
            if constexpr (lanes == 8) {
                // transpose sums and differences separately within each half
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
        interleave_bin_pair(y00, y01, y10, y11, sum01_lo, sum01_hi, diff01_lo, diff01_hi);
        V sum23_lo, sum23_hi, diff23_lo, diff23_hi;
        interleave_bin_pair(y02, y03, y12, y13, sum23_lo, sum23_hi, diff23_lo, diff23_hi);

        static constexpr size_t upper_half = (local_aos ? 4 : 8) * lanes;
        static constexpr size_t second_pair = (local_aos ? 8 : 4) * lanes;
        store_radix8_transpose(d, out_shift, sum01_lo, sum23_lo, diff01_lo, diff23_lo, component_offset,
                               component_offset + 2 * lanes, component_offset + upper_half,
                               component_offset + upper_half + 2 * lanes);
        store_radix8_transpose(d, out_shift, sum01_hi, sum23_hi, diff01_hi, diff23_hi, component_offset + second_pair,
                               component_offset + second_pair + 2 * lanes, component_offset + 12 * lanes,
                               component_offset + 14 * lanes);
    }

    /**
     * stream the first radix-8 pass through two four-point butterflies
     * @tparam is_forward false to swap components on input
     * @tparam D vector tag type
     * @tparam Ptr interleaved, split or aligned AoSoA input view
     * @tparam F scalar type
     * @param d vector tag
     * @param in first sample of arm zero
     * @param out_shift aligned start of the AoSoA output block
     * @param offsets scalar offsets of the eight input arms
     */
    template <bool is_forward, typename D, typename Ptr, typename F>
    HWY_INLINE void radix8_first_pass(D d, Ptr in, F* HWY_RESTRICT out_shift,
                                      const std::array<size_t, 8>& offsets) noexcept {
        static constexpr size_t lanes = hn::MaxLanes(d);
        static constexpr F kInvSqrt2 = static_cast<F>(detail::twiddle::kInvSqrt2);
        const auto inv_sqrt2 = hn::Set(d, kInvSqrt2);
        static constexpr bool local_aos = kUseLaneLocalAoS<F, Ptr>;
        const auto load = [&](const size_t arm, auto& r, auto& i) HWY_ATTR {
            load_first_pass_complex<is_forward>(d, in.shift(offsets[arm]), r, i);
        };

        struct Butterfly {
            hn::Vec<D> r0, r1, r2, r3;
            hn::Vec<D> i0, i1, i2, i3;
        };
        const auto compute_even = [&]() HWY_ATTR {
            hn::Vec<D> a_r, a_i, b_r, b_i;
            load(0, a_r, a_i);
            load(4, b_r, b_i);
            const auto t0_r = hn::Add(a_r, b_r);
            const auto t0_i = hn::Add(a_i, b_i);
            const auto t1_r = hn::Sub(a_r, b_r);
            const auto t1_i = hn::Sub(a_i, b_i);

            load(2, a_r, a_i);
            load(6, b_r, b_i);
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
            load(1, a_r, a_i);
            load(5, b_r, b_i);
            const auto u0_r = hn::Add(a_r, b_r);
            const auto u0_i = hn::Add(a_i, b_i);
            const auto u1_r = hn::Sub(a_r, b_r);
            const auto u1_i = hn::Sub(a_i, b_i);

            load(3, a_r, a_i);
            load(7, b_r, b_i);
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

        // compute the odd arm first for floats to keep fewer vectors live across real stores
        static constexpr bool odd_first = std::is_same_v<F, float>;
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

        store_radix8_first_pass_component<local_aos>(d, out_shift, even.r0, even.r1, even.r2, even.r3, odd.r0, odd.r1,
                                                     odd.r2, odd.r3, 0);

        first.i0 = hn::Load(d, first_imag);
        first.i1 = hn::Load(d, first_imag + lanes);
        first.i2 = hn::Load(d, first_imag + 2 * lanes);
        first.i3 = hn::Load(d, first_imag + 3 * lanes);
        store_radix8_first_pass_component<local_aos>(d, out_shift, even.i0, even.i1, even.i2, even.i3, odd.i0, odd.i1,
                                                     odd.i2, odd.i3, lanes);
    }
}

HWY_AFTER_NAMESPACE();

#endif
