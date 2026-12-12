#if defined(ZLDSP_FFT_COMMON_RADIX_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef ZLDSP_FFT_COMMON_RADIX_HPP_
#undef ZLDSP_FFT_COMMON_RADIX_HPP_
#else
#define ZLDSP_FFT_COMMON_RADIX_HPP_
#endif

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <hwy/highway.h>

#include "zldsp_fft_common_init.hpp"
#include "zldsp_fft_common_structure.hpp"

HWY_BEFORE_NAMESPACE();

namespace zldsp::fft::HWY_NAMESPACE::common {
    namespace hn = hwy::HWY_NAMESPACE;

    /**
     * perform a 4x4 matrix transpose
     * @tparam paired keep corresponding rows of the two 128-bit halves together for the width-4 pass
     * @tparam D
     * @tparam V
     * @param d
     * @param v0
     * @param v1
     * @param v2
     * @param v3
     * @param r0
     * @param r1
     * @param r2
     * @param r3
     */
    template <bool paired = false, typename D, typename V>
    HWY_INLINE void ZLDSP_FFT_VECTORCALL
    transpose_4x4(D d, V v0, V v1, V v2, V v3, V& r0, V& r1, V& r2, V& r3) noexcept {
        static constexpr size_t lanes = hn::MaxLanes(d);
        static constexpr size_t vector_bytes = D{}.MaxBytes();
        static_assert(!paired || lanes == 8);

        const auto t0 = hn::InterleaveLower(d, v0, v1);
        const auto t1 = hn::InterleaveLower(d, v2, v3);
        const auto t2 = hn::InterleaveUpper(d, v0, v1);
        const auto t3 = hn::InterleaveUpper(d, v2, v3);

        if constexpr (lanes == 2) {
            r0 = t0;
            r1 = t1;
            r2 = t2;
            r3 = t3;
        } else if constexpr (lanes == 4) {
            if constexpr (vector_bytes == 32) {
                r0 = hn::ConcatLowerLower(d, t1, t0);
                r1 = hn::ConcatLowerLower(d, t3, t2);
                r2 = hn::ConcatUpperUpper(d, t1, t0);
                r3 = hn::ConcatUpperUpper(d, t3, t2);
            } else {
                hn::Repartition<uint64_t, D> d64;
                r0 = hn::BitCast(d, hn::InterleaveLower(d64, hn::BitCast(d64, t0), hn::BitCast(d64, t1)));
                r1 = hn::BitCast(d, hn::InterleaveUpper(d64, hn::BitCast(d64, t0), hn::BitCast(d64, t1)));
                r2 = hn::BitCast(d, hn::InterleaveLower(d64, hn::BitCast(d64, t2), hn::BitCast(d64, t3)));
                r3 = hn::BitCast(d, hn::InterleaveUpper(d64, hn::BitCast(d64, t2), hn::BitCast(d64, t3)));
            }
        } else if constexpr (lanes == 8) {
            hn::Repartition<uint64_t, D> d64;
            const auto m0 = hn::BitCast(d, hn::InterleaveLower(d64, hn::BitCast(d64, t0), hn::BitCast(d64, t1)));
            const auto m1 = hn::BitCast(d, hn::InterleaveUpper(d64, hn::BitCast(d64, t0), hn::BitCast(d64, t1)));
            const auto m2 = hn::BitCast(d, hn::InterleaveLower(d64, hn::BitCast(d64, t2), hn::BitCast(d64, t3)));
            const auto m3 = hn::BitCast(d, hn::InterleaveUpper(d64, hn::BitCast(d64, t2), hn::BitCast(d64, t3)));
            if constexpr (paired) {
                r0 = m0;
                r1 = m1;
                r2 = m2;
                r3 = m3;
            } else {
                r0 = hn::ConcatLowerLower(d, m1, m0);
                r2 = hn::ConcatUpperUpper(d, m1, m0);
                r1 = hn::ConcatLowerLower(d, m3, m2);
                r3 = hn::ConcatUpperUpper(d, m3, m2);
            }
        }
    }

    /**
     * perform a Stockham DIT radix-4 pass when width >= 8
     * @tparam F
     * @param in_aosoa
     * @param out_aosoa
     * @param n
     * @param width
     * @param w
     */
    template <typename F>
    inline void radix4_aosoa(const F* HWY_RESTRICT in_aosoa, F* HWY_RESTRICT out_aosoa,
                             const size_t n, const size_t width, const F* HWY_RESTRICT w) noexcept {
        in_aosoa = static_cast<const F*>(HWY_ASSUME_ALIGNED(in_aosoa, HWY_ALIGNMENT));
        out_aosoa = static_cast<F*>(HWY_ASSUME_ALIGNED(out_aosoa, HWY_ALIGNMENT));

        static constexpr hn::ScalableTag<F> d;
        static constexpr size_t lanes = hn::MaxLanes(d);

        const auto quarter_n = n >> 2;
        const auto half_n = n >> 1;
        const auto three_quarter_n = quarter_n + half_n;
        const auto three_over_two_n = three_quarter_n << 1;

        const auto double_width = width << 1;
        const auto triple_width = width * 3;
        const auto quad_width = width << 2;
        const auto sextuple_width = triple_width << 1;

        HWY_ASSUME(quarter_n >= lanes);
        HWY_ASSUME((quarter_n % lanes) == 0);
        HWY_ASSUME(width >= lanes);
        HWY_ASSUME((width % lanes) == 0);
        HWY_ASSUME((quarter_n % width) == 0);
        const F* HWY_RESTRICT in_block = in_aosoa;
        const F* HWY_RESTRICT in_end = in_aosoa + (quarter_n << 1);
        F* HWY_RESTRICT out_block = out_aosoa;
        HWY_UNROLL(1)
        for (; in_block < in_end; in_block += double_width, out_block += width << 3) {
            size_t offset = 0;
            const F* HWY_RESTRICT w_shift = w;
            HWY_UNROLL(1)
            for (; offset < double_width; offset += lanes << 1, w_shift += lanes * 6) {
                const F* HWY_RESTRICT in_shift = in_block + offset;

                hn::Vec<decltype(d)> s2_r, s2_i, s3_r, s3_i;
                {
                    const auto w1_r = hn::Load(d, w_shift);
                    const auto w1_i = hn::Load(d, w_shift + lanes);
                    const auto r1 = hn::Load(d, in_shift + half_n);
                    const auto i1 = hn::Load(d, in_shift + half_n + lanes);
                    const auto t1_r = hn::NegMulAdd(i1, w1_i, hn::Mul(r1, w1_r));
                    const auto t1_i = hn::MulAdd(i1, w1_r, hn::Mul(r1, w1_i));

                    const auto w3_r = hn::Load(d, w_shift + lanes * 4);
                    const auto w3_i = hn::Load(d, w_shift + lanes * 5);
                    const auto r3 = hn::Load(d, in_shift + three_over_two_n);
                    const auto i3 = hn::Load(d, in_shift + three_over_two_n + lanes);
                    const auto t3_r = hn::NegMulAdd(i3, w3_i, hn::Mul(r3, w3_r));
                    const auto t3_i = hn::MulAdd(i3, w3_r, hn::Mul(r3, w3_i));

                    s2_r = hn::Add(t1_r, t3_r);
                    s2_i = hn::Add(t1_i, t3_i);
                    s3_r = hn::Sub(t1_r, t3_r);
                    s3_i = hn::Sub(t1_i, t3_i);
                }

                hn::Vec<decltype(d)> s0_r, s0_i, s1_r, s1_i;

                const auto w2_r = hn::Load(d, w_shift + lanes * 2);
                const auto w2_i = hn::Load(d, w_shift + lanes * 3);
                const auto r2 = hn::Load(d, in_shift + n);
                const auto i2 = hn::Load(d, in_shift + n + lanes);
                const auto t2_r = hn::NegMulAdd(i2, w2_i, hn::Mul(r2, w2_r));
                const auto t2_i = hn::MulAdd(i2, w2_r, hn::Mul(r2, w2_i));

                const auto r0 = hn::Load(d, in_shift);
                const auto i0 = hn::Load(d, in_shift + lanes);

                s0_r = hn::Add(r0, t2_r);
                s0_i = hn::Add(i0, t2_i);
                s1_r = hn::Sub(r0, t2_r);
                s1_i = hn::Sub(i0, t2_i);

                F* HWY_RESTRICT out_shift = out_block + offset;

                hn::Store(hn::Add(s0_r, s2_r), d, out_shift);
                hn::Store(hn::Add(s0_i, s2_i), d, out_shift + lanes);
                hn::Store(hn::Add(s1_r, s3_i), d, out_shift + double_width);
                hn::Store(hn::Sub(s1_i, s3_r), d, out_shift + double_width + lanes);
                hn::Store(hn::Sub(s0_r, s2_r), d, out_shift + quad_width);
                hn::Store(hn::Sub(s0_i, s2_i), d, out_shift + quad_width + lanes);
                hn::Store(hn::Sub(s1_r, s3_i), d, out_shift + sextuple_width);
                hn::Store(hn::Add(s1_i, s3_r), d, out_shift + sextuple_width + lanes);
            }
        }
    }

    template <typename F, typename Ptr>
    inline constexpr bool kUseLaneLocalAoS = HWY_TARGET == HWY_AVX2 && std::is_same_v<Ptr, AoSPtr<const F>>;

    template <bool is_forward, bool local_aos, typename D, typename Ptr, typename V>
    HWY_INLINE void load_first_pass_complex(D d, Ptr in, V& real, V& imag) noexcept {
        if constexpr (!local_aos) {
            load_complex<is_forward>(d, in, real, imag);
        } else {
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
    }

    /**
     * perform a Stockham DIT radix-4 first pass and convert data from AoS/SoA to AoSoA
     * @tparam is_forward
     * @tparam paired pair butterflies two apart for lane-local AoS or four apart for SoA
     * @tparam F
     * @tparam Ptr
     * @param in
     * @param out_aosoa
     * @param n
     */
    template <bool is_forward, bool paired = false, typename F, typename Ptr>
    inline void radix4_first_pass_fused_aosoa(Ptr in, F* HWY_RESTRICT out_aosoa, const size_t n) noexcept {
        out_aosoa = static_cast<F*>(HWY_ASSUME_ALIGNED(out_aosoa, HWY_ALIGNMENT));

        static constexpr hn::ScalableTag<F> d;
        static constexpr size_t lanes = hn::MaxLanes(d);

        static constexpr bool local_aos = kUseLaneLocalAoS<F, Ptr> && (paired || std::is_same_v<F, double>);

        static constexpr bool swap_middle = local_aos && lanes == 4;
        static constexpr size_t out_offset1 = (swap_middle ? 4 : 2) * lanes;
        static constexpr size_t out_offset2 = (swap_middle ? 2 : 4) * lanes;

        const size_t quarter_n = n >> 2;
        const size_t in_offset1 = Ptr::get_complex_offset(n >> 2);
        const size_t in_offset2 = Ptr::get_complex_offset(n >> 1);
        const size_t in_offset3 = in_offset1 + in_offset2;

        HWY_ASSUME(quarter_n >= lanes);
        HWY_ASSUME((quarter_n % lanes) == 0);
        for (size_t j = 0; j < quarter_n; j += lanes) {
            const Ptr in_shift = in.shift(Ptr::get_complex_offset(j));
            hn::Vec<decltype(d)> t0_r, t0_i, t1_r, t1_i;
            {
                hn::Vec<decltype(d)> x0_r, x0_i, x2_r, x2_i;

                load_first_pass_complex<is_forward, local_aos>(d, in_shift, x0_r, x0_i);
                load_first_pass_complex<is_forward, local_aos>(d, in_shift.shift(in_offset2), x2_r, x2_i);

                t0_r = hn::Add(x0_r, x2_r);
                t0_i = hn::Add(x0_i, x2_i);
                t1_r = hn::Sub(x0_r, x2_r);
                t1_i = hn::Sub(x0_i, x2_i);
            }
            hn::Vec<decltype(d)> t2_r, t2_i, t3_r, t3_i;
            {
                hn::Vec<decltype(d)> x1_r, x1_i, x3_r, x3_i;
                load_first_pass_complex<is_forward, local_aos>(d, in_shift.shift(in_offset1), x1_r, x1_i);
                load_first_pass_complex<is_forward, local_aos>(d, in_shift.shift(in_offset3), x3_r, x3_i);

                t2_r = hn::Add(x1_r, x3_r);
                t2_i = hn::Add(x1_i, x3_i);
                t3_r = hn::Sub(x1_r, x3_r);
                t3_i = hn::Sub(x1_i, x3_i);
            }
            F* HWY_RESTRICT out_shift = out_aosoa + (j << 3);
            {
                const auto out0_r = hn::Add(t0_r, t2_r);
                const auto out2_r = hn::Sub(t0_r, t2_r);
                const auto out1_r = hn::Add(t1_r, t3_i);
                const auto out3_r = hn::Sub(t1_r, t3_i);

                hn::Vec<decltype(d)> r0, r1, r2, r3;
                transpose_4x4<paired>(d, out0_r, out1_r, out2_r, out3_r, r0, r1, r2, r3);

                hn::Store(r0, d, out_shift);
                hn::Store(r1, d, out_shift + out_offset1);
                hn::Store(r2, d, out_shift + out_offset2);
                hn::Store(r3, d, out_shift + 6 * lanes);
            }
            {
                const auto out0_i = hn::Add(t0_i, t2_i);
                const auto out2_i = hn::Sub(t0_i, t2_i);
                const auto out1_i = hn::Sub(t1_i, t3_r);
                const auto out3_i = hn::Add(t1_i, t3_r);

                hn::Vec<decltype(d)> i0, i1, i2, i3;
                transpose_4x4<paired>(d, out0_i, out1_i, out2_i, out3_i, i0, i1, i2, i3);

                hn::Store(i0, d, out_shift + lanes);
                hn::Store(i1, d, out_shift + out_offset1 + lanes);
                hn::Store(i2, d, out_shift + out_offset2 + lanes);
                hn::Store(i3, d, out_shift + 7 * lanes);
            }
        }
    }

    /**
     * perform a Stockham DIT radix-4 pass when width = 4
     * @tparam paired consume the first pass's paired halves and restore normal group order
     * @tparam local_aos the paired first pass used lane-local AoS loads
     * @tparam F
     * @param in_aosoa
     * @param out_aosoa
     * @param n
     * @param w
     */
    template <bool paired = false, bool local_aos = false, typename F>
    inline void radix4_width4_aosoa(const F* HWY_RESTRICT in_aosoa, F* HWY_RESTRICT out_aosoa,
                                    const size_t n, const F* HWY_RESTRICT w) noexcept {
        in_aosoa = static_cast<const F*>(HWY_ASSUME_ALIGNED(in_aosoa, HWY_ALIGNMENT));
        out_aosoa = static_cast<F*>(HWY_ASSUME_ALIGNED(out_aosoa, HWY_ALIGNMENT));

        static constexpr hn::ScalableTag<F> d;
        static constexpr size_t lanes = hn::MaxLanes(d);
        static constexpr size_t step = (lanes > 4) ? lanes : 4;
        static constexpr size_t vectors_per_step = step / lanes;
        static constexpr size_t width4_size = step;
        static constexpr size_t group_scalars = 2 * 16;
        static constexpr size_t pair_stride = local_aos ? 2 : (paired ? 4 : 1);
        static_assert(!local_aos || paired);

        const size_t quarter_n = n >> 2;
        const size_t half_n = n >> 1;
        const size_t three_quarter_n = quarter_n * 3;
        const auto three_over_two_n = three_quarter_n << 1;

        hn::Vec<decltype(d)> w1_r_hoist, w1_i_hoist, w2_r_hoist, w2_i_hoist, w3_r_hoist, w3_i_hoist;
        if constexpr (vectors_per_step == 1) {
            w1_r_hoist = hn::Load(d, w);
            w1_i_hoist = hn::Load(d, w + width4_size);
            w2_r_hoist = hn::Load(d, w + width4_size * 2);
            w2_i_hoist = hn::Load(d, w + width4_size * 3);
            w3_r_hoist = hn::Load(d, w + width4_size * 4);
            w3_i_hoist = hn::Load(d, w + width4_size * 5);
        }

        HWY_ASSUME(quarter_n >= step);
        HWY_ASSUME((quarter_n % step) == 0);
        const auto process_step = [&](const size_t i, const size_t out_offset) HWY_ATTR {
            HWY_UNROLL(2)
            for (size_t v = 0; v < vectors_per_step; ++v) {
                const size_t vector_index = i + v * lanes;
                const F* HWY_RESTRICT in_shift = in_aosoa + (vector_index << 1);
                hn::Vec<decltype(d)> w1_r, w1_i, w2_r, w2_i, w3_r, w3_i;
                if constexpr (vectors_per_step == 1) {
                    w1_r = w1_r_hoist;
                    w1_i = w1_i_hoist;
                    w2_r = w2_r_hoist;
                    w2_i = w2_i_hoist;
                    w3_r = w3_r_hoist;
                    w3_i = w3_i_hoist;
                } else {
                    const size_t k = (v * lanes) & 3;
                    w1_r = hn::Load(d, w + k);
                    w1_i = hn::Load(d, w + k + width4_size);
                    w2_r = hn::Load(d, w + k + width4_size * 2);
                    w2_i = hn::Load(d, w + k + width4_size * 3);
                    w3_r = hn::Load(d, w + k + width4_size * 4);
                    w3_i = hn::Load(d, w + k + width4_size * 5);
                }

                const auto r1 = hn::Load(d, in_shift + half_n);
                const auto i1 = hn::Load(d, in_shift + half_n + lanes);
                const auto t1_r = hn::NegMulAdd(i1, w1_i, hn::Mul(r1, w1_r));
                const auto t1_i = hn::MulAdd(i1, w1_r, hn::Mul(r1, w1_i));

                const auto r3 = hn::Load(d, in_shift + three_over_two_n);
                const auto i3 = hn::Load(d, in_shift + three_over_two_n + lanes);
                const auto t3_r = hn::NegMulAdd(i3, w3_i, hn::Mul(r3, w3_r));
                const auto t3_i = hn::MulAdd(i3, w3_r, hn::Mul(r3, w3_i));

                const auto s2_r = hn::Add(t1_r, t3_r);
                const auto s2_i = hn::Add(t1_i, t3_i);
                const auto s3_r = hn::Sub(t1_r, t3_r);
                const auto s3_i = hn::Sub(t1_i, t3_i);

                hn::Vec<decltype(d)> s0_r, s0_i, s1_r, s1_i;

                const auto r2 = hn::Load(d, in_shift + n);
                const auto i2 = hn::Load(d, in_shift + n + lanes);
                const auto t2_r = hn::NegMulAdd(i2, w2_i, hn::Mul(r2, w2_r));
                const auto t2_i = hn::MulAdd(i2, w2_r, hn::Mul(r2, w2_i));

                const auto r0 = hn::Load(d, in_shift);
                const auto i0 = hn::Load(d, in_shift + lanes);

                s0_r = hn::Add(r0, t2_r);
                s0_i = hn::Add(i0, t2_i);
                s1_r = hn::Sub(r0, t2_r);
                s1_i = hn::Sub(i0, t2_i);

                const auto out0_r = hn::Add(s0_r, s2_r);
                const auto out0_i = hn::Add(s0_i, s2_i);
                const auto out1_r = hn::Add(s1_r, s3_i);
                const auto out1_i = hn::Sub(s1_i, s3_r);
                const auto out2_r = hn::Sub(s0_r, s2_r);
                const auto out2_i = hn::Sub(s0_i, s2_i);
                const auto out3_r = hn::Sub(s1_r, s3_i);
                const auto out3_i = hn::Add(s1_i, s3_r);

                if constexpr (lanes > 4) {
                    static constexpr size_t upper = pair_stride * group_scalars;
                    F* HWY_RESTRICT out_shift = out_aosoa + out_offset;

                    const auto out01_r_lo = hn::ConcatLowerLower(d, out1_r, out0_r);
                    const auto out01_i_lo = hn::ConcatLowerLower(d, out1_i, out0_i);
                    const auto out23_r_lo = hn::ConcatLowerLower(d, out3_r, out2_r);
                    const auto out23_i_lo = hn::ConcatLowerLower(d, out3_i, out2_i);

                    const auto out01_r_hi = hn::ConcatUpperUpper(d, out1_r, out0_r);
                    const auto out01_i_hi = hn::ConcatUpperUpper(d, out1_i, out0_i);
                    const auto out23_r_hi = hn::ConcatUpperUpper(d, out3_r, out2_r);
                    const auto out23_i_hi = hn::ConcatUpperUpper(d, out3_i, out2_i);

                    hn::Store(out01_r_lo, d, out_shift);
                    hn::Store(out01_i_lo, d, out_shift + lanes);
                    hn::Store(out23_r_lo, d, out_shift + lanes * 2);
                    hn::Store(out23_i_lo, d, out_shift + lanes * 3);
                    hn::Store(out01_r_hi, d, out_shift + upper);
                    hn::Store(out01_i_hi, d, out_shift + upper + lanes);
                    hn::Store(out23_r_hi, d, out_shift + upper + lanes * 2);
                    hn::Store(out23_i_hi, d, out_shift + upper + lanes * 3);
                } else {
                    const size_t k = (v * lanes) & 3;
                    F* HWY_RESTRICT out_shift = out_aosoa + out_offset + k * 2;

                    hn::Store(out0_r, d, out_shift);
                    hn::Store(out0_i, d, out_shift + lanes);
                    hn::Store(out1_r, d, out_shift + 8);
                    hn::Store(out1_i, d, out_shift + 8 + lanes);
                    hn::Store(out2_r, d, out_shift + 16);
                    hn::Store(out2_i, d, out_shift + 16 + lanes);
                    hn::Store(out3_r, d, out_shift + 24);
                    hn::Store(out3_i, d, out_shift + 24 + lanes);
                }
            }
        };
        if constexpr (paired) {
            static_assert(lanes == 8);
            HWY_ASSUME(quarter_n % (pair_stride * step) == 0);
            HWY_UNROLL(1)
            for (size_t start = 0; start < quarter_n; start += pair_stride * step) {
                if constexpr (local_aos) {
                    process_step(start, start * 8);
                    process_step(start + step, start * 8 + group_scalars);
                } else {
                    HWY_UNROLL(1)
                    for (size_t t = 0; t < pair_stride; ++t) {
                        process_step(start + t * step, start * 8 + t * group_scalars);
                    }
                }
            }
        } else {
            for (size_t i = 0; i < quarter_n; i += step) {
                process_step(i, i * 8);
            }
        }
    }

    /**
     * perform a Stockham DIT radix-4 last pass and convert data from AoSoA to AoS/SoA
     * @tparam is_forward
     * @tparam F
     * @tparam Ptr
     * @param in_aosoa
     * @param out
     * @param n
     * @param width
     * @param w
     */
    template <bool is_forward, typename F, typename Ptr>
    inline void radix4_last_pass_fused_aosoa(const F* HWY_RESTRICT in_aosoa, Ptr out,
                                             const size_t n, const size_t width,
                                             const F* HWY_RESTRICT w) noexcept {
        in_aosoa = static_cast<const F*>(HWY_ASSUME_ALIGNED(in_aosoa, HWY_ALIGNMENT));

        static constexpr hn::ScalableTag<F> d;
        static constexpr size_t lanes = hn::MaxLanes(d);

        const size_t quarter_n = n >> 2;
        const size_t half_n = n >> 1;
        const size_t three_quarter_n = quarter_n * 3;

        const size_t in_offset1 = quarter_n << 1;
        const size_t in_offset2 = half_n << 1;
        const size_t in_offset3 = three_quarter_n << 1;

        const size_t out_offset1 = Ptr::get_complex_offset(quarter_n);
        const size_t out_offset2 = Ptr::get_complex_offset(half_n);
        const size_t out_offset3 = out_offset1 + out_offset2;
        const size_t out_step = Ptr::get_complex_offset(lanes);

        const F* HWY_RESTRICT in_shift = in_aosoa;
        const F* HWY_RESTRICT const in_end = in_aosoa + in_offset1;
        const F* HWY_RESTRICT w_shift = w;
        Ptr out_shift = out;

        HWY_ASSUME(width == quarter_n);
        HWY_ASSUME(quarter_n >= lanes);
        HWY_ASSUME((quarter_n % lanes) == 0);
        for (; in_shift < in_end; in_shift += lanes << 1, w_shift += lanes * 6, out_shift = out_shift.shift(out_step)) {
            hn::Vec<decltype(d)> t1_r, t1_i;
            {
                const auto w1_r = hn::Load(d, w_shift);
                const auto w1_i = hn::Load(d, w_shift + lanes);
                const auto r1 = hn::Load(d, in_shift + in_offset1);
                const auto i1 = hn::Load(d, in_shift + in_offset1 + lanes);
                t1_r = hn::NegMulAdd(i1, w1_i, hn::Mul(r1, w1_r));
                t1_i = hn::MulAdd(i1, w1_r, hn::Mul(r1, w1_i));
            }
            hn::Vec<decltype(d)> t3_r, t3_i;
            {
                const auto w3_r = hn::Load(d, w_shift + lanes * 4);
                const auto w3_i = hn::Load(d, w_shift + lanes * 5);
                const auto r3 = hn::Load(d, in_shift + in_offset3);
                const auto i3 = hn::Load(d, in_shift + in_offset3 + lanes);
                t3_r = hn::NegMulAdd(i3, w3_i, hn::Mul(r3, w3_r));
                t3_i = hn::MulAdd(i3, w3_r, hn::Mul(r3, w3_i));
            }

            const auto s2_r = hn::Add(t1_r, t3_r);
            const auto s2_i = hn::Add(t1_i, t3_i);
            const auto s3_r = hn::Sub(t1_r, t3_r);
            const auto s3_i = hn::Sub(t1_i, t3_i);

            hn::Vec<decltype(d)> t2_r, t2_i;
            {
                const auto w2_r = hn::Load(d, w_shift + lanes * 2);
                const auto w2_i = hn::Load(d, w_shift + lanes * 3);
                const auto r2 = hn::Load(d, in_shift + in_offset2);
                const auto i2 = hn::Load(d, in_shift + in_offset2 + lanes);
                t2_r = hn::NegMulAdd(i2, w2_i, hn::Mul(r2, w2_r));
                t2_i = hn::MulAdd(i2, w2_r, hn::Mul(r2, w2_i));
            }

            const auto r0 = hn::Load(d, in_shift);
            const auto i0 = hn::Load(d, in_shift + lanes);
            const auto s0_r = hn::Add(r0, t2_r);
            const auto s0_i = hn::Add(i0, t2_i);
            const auto s1_r = hn::Sub(r0, t2_r);
            const auto s1_i = hn::Sub(i0, t2_i);

            store_complex<is_forward>(d, out_shift, hn::Add(s0_r, s2_r), hn::Add(s0_i, s2_i));
            store_complex<is_forward>(d, out_shift.shift(out_offset2), hn::Sub(s0_r, s2_r), hn::Sub(s0_i, s2_i));
            store_complex<is_forward>(d, out_shift.shift(out_offset1), hn::Add(s1_r, s3_i), hn::Sub(s1_i, s3_r));
            store_complex<is_forward>(d, out_shift.shift(out_offset3), hn::Sub(s1_r, s3_i), hn::Add(s1_i, s3_r));
        }
    }

    /**
     * finish one of the streamed 256-bit radix-8 transposes
     * @tparam D
     * @tparam F
     * @param d
     * @param out_shift
     * @param t0
     * @param t1
     * @param t2
     * @param t3
     * @param out_offset0
     * @param out_offset1
     * @param out_offset2
     * @param out_offset3
     */
    template <typename D, typename F>
    HWY_INLINE void ZLDSP_FFT_VECTORCALL store_radix8_transpose(D d, F* HWY_RESTRICT out_shift,
                                                                hn::Vec<D> t0, hn::Vec<D> t1,
                                                                hn::Vec<D> t2, hn::Vec<D> t3,
                                                                const size_t out_offset0,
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
     * @tparam D
     * @tparam F
     * @param d
     * @param out_shift
     * @param y00
     * @param y01
     * @param y02
     * @param y03
     * @param y10
     * @param y11
     * @param y12
     * @param y13
     * @param component_offset
     */
    template <bool local_aos, typename D, typename F>
    HWY_INLINE void ZLDSP_FFT_VECTORCALL store_radix8_first_pass_component(D d, F* HWY_RESTRICT out_shift,
                                                                           hn::Vec<D> y00, hn::Vec<D> y01,
                                                                           hn::Vec<D> y02, hn::Vec<D> y03,
                                                                           hn::Vec<D> y10, hn::Vec<D> y11,
                                                                           hn::Vec<D> y12, hn::Vec<D> y13,
                                                                           const size_t component_offset) noexcept {
        static constexpr size_t lanes = hn::MaxLanes(d);

        using V = hn::Vec<D>;
        const auto interleave_pair = [&](V even0, V even1, V odd0, V odd1,
                                         V& sum_lo, V& sum_hi, V& diff_lo, V& diff_hi) HWY_ATTR {
            if constexpr (lanes == 8) {
                // Start separate 4x4 transposes for the sums and differences in each 128-bit half.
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
        store_radix8_transpose(d, out_shift,
                               sum01_lo, sum23_lo, diff01_lo, diff23_lo,
                               component_offset, component_offset + 2 * lanes,
                               component_offset + upper_half, component_offset + upper_half + 2 * lanes);
        store_radix8_transpose(d, out_shift,
                               sum01_hi, sum23_hi, diff01_hi, diff23_hi,
                               component_offset + second_pair, component_offset + second_pair + 2 * lanes,
                               component_offset + 12 * lanes, component_offset + 14 * lanes);
    }

    /**
     * perform a 256-bit radix-8 first pass using bounded scratch and streamed transposes
     * @tparam local_aos keep the lane-local AoS unpack order until the stores
     * @tparam D
     * @tparam Load
     * @tparam F
     * @param d
     * @param load
     * @param out_shift
     * @param in_offset1
     * @param in_offset2
     * @param in_offset3
     * @param in_offset4
     * @param in_offset5
     * @param in_offset6
     * @param in_offset7
     */
    template <bool local_aos = false, typename D, typename Load, typename F>
    HWY_INLINE void radix8_first_pass_low_live(D d, Load&& load, F* HWY_RESTRICT out_shift,
                                               const size_t in_offset1, const size_t in_offset2,
                                               const size_t in_offset3, const size_t in_offset4,
                                               const size_t in_offset5, const size_t in_offset6,
                                               const size_t in_offset7) noexcept {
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

        static constexpr bool odd_first = HWY_TARGET == HWY_AVX2 && std::is_same_v<F, float>;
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

        store_radix8_first_pass_component<local_aos>(d, out_shift,
                                                     even.r0, even.r1, even.r2, even.r3,
                                                     odd.r0, odd.r1, odd.r2, odd.r3,
                                                     0);

        first.i0 = hn::Load(d, first_imag);
        first.i1 = hn::Load(d, first_imag + lanes);
        first.i2 = hn::Load(d, first_imag + 2 * lanes);
        first.i3 = hn::Load(d, first_imag + 3 * lanes);
        store_radix8_first_pass_component<local_aos>(d, out_shift,
                                                     even.i0, even.i1, even.i2, even.i3,
                                                     odd.i0, odd.i1, odd.i2, odd.i3,
                                                     lanes);
    }

    /**
     * perform a Stockham DIT radix-8 first pass and convert data from AoS/SoA to AoSoA
     * @tparam is_forward
     * @tparam F
     * @tparam Ptr
     * @param in
     * @param out_aosoa
     * @param n
     */
    template <bool is_forward, typename F, typename Ptr>
    inline void radix8_first_pass_fused_aosoa(Ptr in, F* HWY_RESTRICT out_aosoa, const size_t n) noexcept {
        out_aosoa = static_cast<F*>(HWY_ASSUME_ALIGNED(out_aosoa, HWY_ALIGNMENT));

        static constexpr hn::ScalableTag<F> d;
        static constexpr size_t lanes = hn::MaxLanes(d);
        static constexpr size_t vector_bytes = d.MaxBytes();

        const size_t eighth_n = n >> 3;

        const size_t in_offset1 = Ptr::get_complex_offset(eighth_n);
        const size_t in_offset2 = Ptr::get_complex_offset(n >> 2);
        const size_t in_offset3 = in_offset1 + in_offset2;
        const size_t in_offset4 = Ptr::get_complex_offset(n >> 1);
        const size_t in_offset5 = in_offset1 + in_offset4;
        const size_t in_offset6 = in_offset2 + in_offset4;
        const size_t in_offset7 = in_offset1 + in_offset6;

        HWY_ASSUME(eighth_n >= lanes);
        HWY_ASSUME((eighth_n % lanes) == 0);
        if constexpr (vector_bytes == 32) {
            static constexpr bool local_aos = kUseLaneLocalAoS<F, Ptr>;
            for (size_t j = 0; j < eighth_n; j += lanes) {
                const Ptr in_shift = in.shift(Ptr::get_complex_offset(j));
                auto load = [&](const size_t offset, auto& r, auto& i) HWY_ATTR {
                    load_first_pass_complex<is_forward, local_aos>(d, in_shift.shift(offset), r, i);
                };
                F* HWY_RESTRICT out_shift = out_aosoa + (j << 4);
                radix8_first_pass_low_live<local_aos>(d, load, out_shift,
                                                      in_offset1, in_offset2, in_offset3, in_offset4,
                                                      in_offset5, in_offset6, in_offset7);
            }
        } else {
            static constexpr F kInvSqrt2 = static_cast<F>(detail::twiddle::kInvSqrt2);
            const auto inv_sqrt2 = hn::Set(d, kInvSqrt2);
            for (size_t j = 0; j < eighth_n; j += lanes) {
                const Ptr in_shift = in.shift(Ptr::get_complex_offset(j));

                hn::Vec<decltype(d)> y00_r, y00_i, y02_r, y02_i, y01_r, y01_i, y03_r, y03_i;
                {
                    hn::Vec<decltype(d)> a_r, a_i, b_r, b_i;

                    load_complex<is_forward>(d, in_shift, a_r, a_i);
                    load_complex<is_forward>(d, in_shift.shift(in_offset4), b_r, b_i);
                    const auto t0_r = hn::Add(a_r, b_r), t0_i = hn::Add(a_i, b_i);
                    const auto t1_r = hn::Sub(a_r, b_r), t1_i = hn::Sub(a_i, b_i);

                    load_complex<is_forward>(d, in_shift.shift(in_offset2), a_r, a_i);
                    load_complex<is_forward>(d, in_shift.shift(in_offset6), b_r, b_i);
                    const auto t2_r = hn::Add(a_r, b_r), t2_i = hn::Add(a_i, b_i);
                    const auto t3_r = hn::Sub(a_r, b_r), t3_i = hn::Sub(a_i, b_i);

                    y00_r = hn::Add(t0_r, t2_r);
                    y00_i = hn::Add(t0_i, t2_i);
                    y02_r = hn::Sub(t0_r, t2_r);
                    y02_i = hn::Sub(t0_i, t2_i);
                    y01_r = hn::Add(t1_r, t3_i);
                    y01_i = hn::Sub(t1_i, t3_r);
                    y03_r = hn::Sub(t1_r, t3_i);
                    y03_i = hn::Add(t1_i, t3_r);
                }

                hn::Vec<decltype(d)> y10_r, y10_i, y12_r, y12_i, y11_r, y11_i, y13_r, y13_i;
                {
                    hn::Vec<decltype(d)> a_r, a_i, b_r, b_i;

                    load_complex<is_forward>(d, in_shift.shift(in_offset1), a_r, a_i);
                    load_complex<is_forward>(d, in_shift.shift(in_offset5), b_r, b_i);
                    const auto u0_r = hn::Add(a_r, b_r), u0_i = hn::Add(a_i, b_i);
                    const auto u1_r = hn::Sub(a_r, b_r), u1_i = hn::Sub(a_i, b_i);

                    load_complex<is_forward>(d, in_shift.shift(in_offset3), a_r, a_i);
                    load_complex<is_forward>(d, in_shift.shift(in_offset7), b_r, b_i);
                    const auto u2_r = hn::Add(a_r, b_r), u2_i = hn::Add(a_i, b_i);
                    const auto u3_r = hn::Sub(a_r, b_r), u3_i = hn::Sub(a_i, b_i);

                    y10_r = hn::Add(u0_r, u2_r);
                    y10_i = hn::Add(u0_i, u2_i);
                    y12_r = hn::Sub(u0_r, u2_r);
                    y12_i = hn::Sub(u0_i, u2_i);
                    y11_r = hn::Add(u1_r, u3_i);
                    y11_i = hn::Sub(u1_i, u3_r);
                    y13_r = hn::Sub(u1_r, u3_i);
                    y13_i = hn::Add(u1_i, u3_r);
                }

                {
                    const auto v1_r = hn::Mul(hn::Add(y11_r, y11_i), inv_sqrt2);
                    const auto v1_i = hn::Mul(hn::Sub(y11_i, y11_r), inv_sqrt2);
                    y11_r = v1_r;
                    y11_i = v1_i;

                    const auto v2_r = y12_i;
                    const auto v2_i = hn::Neg(y12_r);
                    y12_r = v2_r;
                    y12_i = v2_i;

                    const auto v3_r = hn::Mul(hn::Sub(y13_i, y13_r), inv_sqrt2);
                    const auto v3_i = hn::Mul(hn::Neg(hn::Add(y13_r, y13_i)), inv_sqrt2);
                    y13_r = v3_r;
                    y13_i = v3_i;
                }

                F* HWY_RESTRICT out_shift = out_aosoa + (j << 4);
                {
                    const auto il_00 = hn::InterleaveLower(d, hn::Add(y00_r, y10_r), hn::Sub(y00_r, y10_r));
                    const auto il_01 = hn::InterleaveLower(d, hn::Add(y01_r, y11_r), hn::Sub(y01_r, y11_r));
                    const auto il_02 = hn::InterleaveLower(d, hn::Add(y02_r, y12_r), hn::Sub(y02_r, y12_r));
                    const auto il_03 = hn::InterleaveLower(d, hn::Add(y03_r, y13_r), hn::Sub(y03_r, y13_r));

                    hn::Vec<decltype(d)> r0, r1, r2, r3;
                    transpose_4x4(d, il_00, il_01, il_02, il_03, r0, r1, r2, r3);

                    hn::Store(r0, d, out_shift);
                    hn::Store(r1, d, out_shift + 2 * lanes);
                    hn::Store(r2, d, out_shift + 4 * lanes);
                    hn::Store(r3, d, out_shift + 6 * lanes);
                }

                {
                    const auto iu_00 = hn::InterleaveUpper(d, hn::Add(y00_r, y10_r), hn::Sub(y00_r, y10_r));
                    const auto iu_01 = hn::InterleaveUpper(d, hn::Add(y01_r, y11_r), hn::Sub(y01_r, y11_r));
                    const auto iu_02 = hn::InterleaveUpper(d, hn::Add(y02_r, y12_r), hn::Sub(y02_r, y12_r));
                    const auto iu_03 = hn::InterleaveUpper(d, hn::Add(y03_r, y13_r), hn::Sub(y03_r, y13_r));

                    hn::Vec<decltype(d)> r0, r1, r2, r3;
                    transpose_4x4(d, iu_00, iu_01, iu_02, iu_03, r0, r1, r2, r3);

                    hn::Store(r0, d, out_shift + 8 * lanes);
                    hn::Store(r1, d, out_shift + 10 * lanes);
                    hn::Store(r2, d, out_shift + 12 * lanes);
                    hn::Store(r3, d, out_shift + 14 * lanes);
                }

                {
                    const auto il_00 = hn::InterleaveLower(d, hn::Add(y00_i, y10_i), hn::Sub(y00_i, y10_i));
                    const auto il_01 = hn::InterleaveLower(d, hn::Add(y01_i, y11_i), hn::Sub(y01_i, y11_i));
                    const auto il_02 = hn::InterleaveLower(d, hn::Add(y02_i, y12_i), hn::Sub(y02_i, y12_i));
                    const auto il_03 = hn::InterleaveLower(d, hn::Add(y03_i, y13_i), hn::Sub(y03_i, y13_i));

                    hn::Vec<decltype(d)> i0, i1, i2, i3;
                    transpose_4x4(d, il_00, il_01, il_02, il_03, i0, i1, i2, i3);

                    hn::Store(i0, d, out_shift + lanes);
                    hn::Store(i1, d, out_shift + 3 * lanes);
                    hn::Store(i2, d, out_shift + 5 * lanes);
                    hn::Store(i3, d, out_shift + 7 * lanes);
                }

                {
                    const auto iu_00 = hn::InterleaveUpper(d, hn::Add(y00_i, y10_i), hn::Sub(y00_i, y10_i));
                    const auto iu_01 = hn::InterleaveUpper(d, hn::Add(y01_i, y11_i), hn::Sub(y01_i, y11_i));
                    const auto iu_02 = hn::InterleaveUpper(d, hn::Add(y02_i, y12_i), hn::Sub(y02_i, y12_i));
                    const auto iu_03 = hn::InterleaveUpper(d, hn::Add(y03_i, y13_i), hn::Sub(y03_i, y13_i));

                    hn::Vec<decltype(d)> i0, i1, i2, i3;
                    transpose_4x4(d, iu_00, iu_01, iu_02, iu_03, i0, i1, i2, i3);

                    hn::Store(i0, d, out_shift + 9 * lanes);
                    hn::Store(i1, d, out_shift + 11 * lanes);
                    hn::Store(i2, d, out_shift + 13 * lanes);
                    hn::Store(i3, d, out_shift + 15 * lanes);
                }
            }
        }
    }

    /**
     * load or reconstruct one arm's twiddle factor for a macro DIF butterfly
     * @tparam reconstruct multiply coarse and fine twiddle factors in registers
     * @tparam arm 1-based radix-4 arm index (1, 2, or 3)
     * @tparam D
     * @tparam F
     * @param d
     * @param w dense twiddles or SIMD-block fine factors
     * @param coarse six scalar coarse factors for the tile, when reconstructing
     * @param wr
     * @param wi
     */
    template <bool reconstruct, size_t arm, typename D, typename F>
    HWY_INLINE void load_macro_dif_twiddle(D d, const F* HWY_RESTRICT w, const F* HWY_RESTRICT coarse,
                                           hn::Vec<D>& wr, hn::Vec<D>& wi) noexcept {
        static constexpr size_t lanes = hn::MaxLanes(d);
        static constexpr size_t component = 2 * (arm - 1);
        const auto fr = hn::Load(d, w + component * lanes);
        const auto fi = hn::Load(d, w + (component + 1) * lanes);
        if constexpr (reconstruct) {
            const auto cr = hn::Set(d, coarse[component]);
            const auto ci = hn::Set(d, coarse[component + 1]);
            wr = hn::NegMulAdd(fi, ci, hn::Mul(fr, cr));
            wi = hn::MulAdd(fi, cr, hn::Mul(fr, ci));
        } else {
            wr = fr;
            wi = fi;
        }
    }

    /**
     * perform a subrange of a Cooley-Tukey DIF radix-4 first pass with the full node's arm spacing
     * @tparam is_forward
     * @tparam reconstruct multiply coarse and fine twiddle factors in registers
     * @tparam F
     * @tparam Ptr
     * @param in
     * @param out_aosoa
     * @param n
     * @param count number of butterfly positions, starting at the shifted input/output pointers
     * @param w dense twiddles or the SIMD-block fine factors
     * @param coarse six scalar coarse factors for the tile, when reconstructing
     */
    template <bool is_forward, bool reconstruct = false, typename F, typename Ptr>
    HWY_INLINE void radix4_first_pass_dif_fused_aosoa_range(Ptr in, F* HWY_RESTRICT out_aosoa,
                                                            const size_t n, const size_t count,
                                                            const F* HWY_RESTRICT w,
                                                            const F* HWY_RESTRICT coarse = nullptr) noexcept {
        static constexpr hn::ScalableTag<F> d;
        static constexpr size_t lanes = hn::MaxLanes(d);

        const size_t quarter_n = n >> 2;

        const size_t in_offset1 = Ptr::get_complex_offset(quarter_n);
        const size_t in_offset2 = Ptr::get_complex_offset(n >> 1);
        const size_t in_offset3 = in_offset1 + in_offset2;

        const size_t out_offset1 = quarter_n << 1;
        const size_t out_offset2 = n;
        const size_t out_offset3 = out_offset1 + out_offset2;

        HWY_ASSUME(quarter_n >= lanes);
        HWY_ASSUME((quarter_n % lanes) == 0);
        HWY_ASSUME(count > 0 && count <= quarter_n);
        HWY_ASSUME((count % lanes) == 0);
        for (size_t i = 0; i < count; i += lanes) {
            const Ptr in_shift = in.shift(Ptr::get_complex_offset(i));

            const F* HWY_RESTRICT w_shift = w + i * 6;
            F* HWY_RESTRICT out_shift = out_aosoa + (i << 1);

            hn::Vec<decltype(d)> r0, i0, r2, i2;
            load_complex<is_forward>(d, in_shift, r0, i0);
            load_complex<is_forward>(d, in_shift.shift(in_offset2), r2, i2);
            const auto t0_r = hn::Add(r0, r2);
            const auto t0_i = hn::Add(i0, i2);
            const auto t1_r = hn::Sub(r0, r2);
            const auto t1_i = hn::Sub(i0, i2);

            hn::Vec<decltype(d)> r1, i1, r3, i3;
            load_complex<is_forward>(d, in_shift.shift(in_offset1), r1, i1);
            load_complex<is_forward>(d, in_shift.shift(in_offset3), r3, i3);
            // finish one component's sum and difference together to shorten input lifetimes
            const auto t2_r = hn::Add(r1, r3);
            const auto t3_r = hn::Sub(r1, r3);
            const auto t2_i = hn::Add(i1, i3);
            const auto t3_i = hn::Sub(i1, i3);
            {
                const auto y0_r = hn::Add(t0_r, t2_r);
                const auto y0_i = hn::Add(t0_i, t2_i);
                hn::Store(y0_r, d, out_shift);
                hn::Store(y0_i, d, out_shift + lanes);
            }
            {
                const auto y2_r = hn::Sub(t0_r, t2_r);
                const auto y2_i = hn::Sub(t0_i, t2_i);
                hn::Vec<decltype(d)> w2_r, w2_i;
                load_macro_dif_twiddle<reconstruct, 2>(d, w_shift, coarse, w2_r, w2_i);
                const auto out2_r = hn::NegMulAdd(y2_i, w2_i, hn::Mul(y2_r, w2_r));
                const auto out2_i = hn::MulAdd(y2_i, w2_r, hn::Mul(y2_r, w2_i));

                hn::Store(out2_r, d, out_shift + out_offset2);
                hn::Store(out2_i, d, out_shift + out_offset2 + lanes);
            }
            {
                const auto y1_r = hn::Add(t1_r, t3_i);
                const auto y1_i = hn::Sub(t1_i, t3_r);
                hn::Vec<decltype(d)> w1_r, w1_i;
                load_macro_dif_twiddle<reconstruct, 1>(d, w_shift, coarse, w1_r, w1_i);
                const auto out1_r = hn::NegMulAdd(y1_i, w1_i, hn::Mul(y1_r, w1_r));
                const auto out1_i = hn::MulAdd(y1_i, w1_r, hn::Mul(y1_r, w1_i));

                hn::Store(out1_r, d, out_shift + out_offset1);
                hn::Store(out1_i, d, out_shift + out_offset1 + lanes);
            }
            {
                const auto y3_r = hn::Sub(t1_r, t3_i);
                const auto y3_i = hn::Add(t1_i, t3_r);
                hn::Vec<decltype(d)> w3_r, w3_i;
                load_macro_dif_twiddle<reconstruct, 3>(d, w_shift, coarse, w3_r, w3_i);
                const auto out3_r = hn::NegMulAdd(y3_i, w3_i, hn::Mul(y3_r, w3_r));
                const auto out3_i = hn::MulAdd(y3_i, w3_r, hn::Mul(y3_r, w3_i));

                hn::Store(out3_r, d, out_shift + out_offset3);
                hn::Store(out3_i, d, out_shift + out_offset3 + lanes);
            }
        }
    }

    /**
     * perform a subrange of a Cooley-Tukey DIF radix-4 block with the full node's arm spacing
     * @tparam reconstruct multiply coarse and fine twiddle factors in registers
     * @tparam F
     * @param workspace
     * @param width
     * @param count number of butterfly positions, starting at the shifted workspace pointer
     * @param w dense twiddles or the SIMD-block fine factors
     * @param coarse six scalar coarse factors for the tile, when reconstructing
     */
    template <bool reconstruct = false, typename F>
    HWY_INLINE void radix4_dif_aosoa_block_range(F* HWY_RESTRICT workspace, const size_t width,
                                                 const size_t count, const F* HWY_RESTRICT w,
                                                 const F* HWY_RESTRICT coarse = nullptr) noexcept {
        static constexpr hn::ScalableTag<F> d;
        static constexpr size_t lanes = hn::MaxLanes(d);

        const size_t offset1 = width << 1;
        const size_t offset2 = width << 2;
        const size_t offset3 = offset1 + offset2;

        HWY_ASSUME(width >= lanes);
        HWY_ASSUME((width % lanes) == 0);
        HWY_ASSUME(count > 0 && count <= width);
        HWY_ASSUME((count % lanes) == 0);
        for (size_t i = 0; i < count; i += lanes) {
            const F* HWY_RESTRICT w_shift = w + i * 6;
            F* HWY_RESTRICT data_shift = workspace + (i << 1);

            const auto r0 = hn::Load(d, data_shift);
            const auto i0 = hn::Load(d, data_shift + lanes);
            const auto r2 = hn::Load(d, data_shift + offset2);
            const auto i2 = hn::Load(d, data_shift + offset2 + lanes);

            const auto t0_r = hn::Add(r0, r2);
            const auto t0_i = hn::Add(i0, i2);
            const auto t1_r = hn::Sub(r0, r2);
            const auto t1_i = hn::Sub(i0, i2);

            const auto r1 = hn::Load(d, data_shift + offset1);
            const auto i1 = hn::Load(d, data_shift + offset1 + lanes);
            const auto r3 = hn::Load(d, data_shift + offset3);
            const auto i3 = hn::Load(d, data_shift + offset3 + lanes);

            const auto t2_r = hn::Add(r1, r3);
            const auto t2_i = hn::Add(i1, i3);
            const auto t3_r = hn::Sub(r1, r3);
            const auto t3_i = hn::Sub(i1, i3);

            {
                const auto y0_r = hn::Add(t0_r, t2_r);
                const auto y0_i = hn::Add(t0_i, t2_i);

                hn::Store(y0_r, d, data_shift);
                hn::Store(y0_i, d, data_shift + lanes);
            }
            {
                const auto y2_r = hn::Sub(t0_r, t2_r);
                const auto y2_i = hn::Sub(t0_i, t2_i);
                hn::Vec<decltype(d)> w2_r, w2_i;
                load_macro_dif_twiddle<reconstruct, 2>(d, w_shift, coarse, w2_r, w2_i);
                const auto out2_r = hn::NegMulAdd(y2_i, w2_i, hn::Mul(y2_r, w2_r));
                const auto out2_i = hn::MulAdd(y2_i, w2_r, hn::Mul(y2_r, w2_i));

                hn::Store(out2_r, d, data_shift + offset2);
                hn::Store(out2_i, d, data_shift + offset2 + lanes);
            }
            {
                const auto y1_r = hn::Add(t1_r, t3_i);
                const auto y1_i = hn::Sub(t1_i, t3_r);
                hn::Vec<decltype(d)> w1_r, w1_i;
                load_macro_dif_twiddle<reconstruct, 1>(d, w_shift, coarse, w1_r, w1_i);
                const auto out1_r = hn::NegMulAdd(y1_i, w1_i, hn::Mul(y1_r, w1_r));
                const auto out1_i = hn::MulAdd(y1_i, w1_r, hn::Mul(y1_r, w1_i));

                hn::Store(out1_r, d, data_shift + offset1);
                hn::Store(out1_i, d, data_shift + offset1 + lanes);
            }
            {
                const auto y3_r = hn::Sub(t1_r, t3_i);
                const auto y3_i = hn::Add(t1_i, t3_r);
                hn::Vec<decltype(d)> w3_r, w3_i;
                load_macro_dif_twiddle<reconstruct, 3>(d, w_shift, coarse, w3_r, w3_i);
                const auto out3_r = hn::NegMulAdd(y3_i, w3_i, hn::Mul(y3_r, w3_r));
                const auto out3_i = hn::MulAdd(y3_i, w3_r, hn::Mul(y3_r, w3_i));

                hn::Store(out3_r, d, data_shift + offset3);
                hn::Store(out3_i, d, data_shift + offset3 + lanes);
            }
        }
    }

    /**
     * perform a Cooley-Tukey DIF radix-4 first pass and convert data from AoS/SoA to AoSoA
     * @tparam is_forward
     * @tparam F
     * @tparam Ptr
     * @param in
     * @param out_aosoa
     * @param n
     * @param w
     */
    template <bool is_forward, typename F, typename Ptr>
    inline void radix4_first_pass_dif_fused_aosoa(Ptr in, F* HWY_RESTRICT out_aosoa,
                                                  const size_t n, const F* HWY_RESTRICT w) noexcept {
        out_aosoa = static_cast<F*>(HWY_ASSUME_ALIGNED(out_aosoa, HWY_ALIGNMENT));
        radix4_first_pass_dif_fused_aosoa_range<is_forward>(in, out_aosoa, n, n >> 2, w);
    }

    /**
     * perform one Cooley-Tukey DIF radix-4 block when width >= lanes
     * @tparam F
     * @param workspace
     * @param width
     * @param w
     */
    template <typename F>
    HWY_INLINE void radix4_dif_aosoa_block(F* HWY_RESTRICT workspace, const size_t width,
                                           const F* HWY_RESTRICT w) noexcept {
        radix4_dif_aosoa_block_range(workspace, width, width, w);
    }

    /**
     * perform a Cooley-Tukey DIF radix-4 first pass with compact twiddles
     * @tparam is_forward
     * @tparam F
     * @tparam Ptr
     * @param in
     * @param out_aosoa
     * @param n
     * @param w
     * @param tile_width
     */
    template <bool is_forward, typename F, typename Ptr>
    inline void radix4_first_pass_dif_compact_aosoa(Ptr in, F* HWY_RESTRICT out_aosoa,
                                                    const size_t n, const F* HWY_RESTRICT w,
                                                    const size_t tile_width) noexcept {
        out_aosoa = static_cast<F*>(HWY_ASSUME_ALIGNED(out_aosoa, HWY_ALIGNMENT));
        const size_t width = n >> 2;
        // the first tile's coarse factors are unity
        radix4_first_pass_dif_fused_aosoa_range<is_forward>(in, out_aosoa, n, tile_width, w);
        const F* HWY_RESTRICT coarse = w + 6 * (tile_width + 1);
        for (size_t begin = tile_width; begin < width; begin += tile_width, coarse += 6) {
            radix4_first_pass_dif_fused_aosoa_range<is_forward, true>(
                in.shift(Ptr::get_complex_offset(begin)), out_aosoa + 2 * begin, n, tile_width, w, coarse);
        }
    }

    /**
     * perform a complete Cooley-Tukey DIF radix-4 stage
     * @tparam F
     * @param workspace
     * @param n
     * @param width
     * @param w
     */
    template <typename F>
    inline void radix4_dif_aosoa_inplace(F* HWY_RESTRICT workspace, const size_t n, const size_t width,
                                         const F* HWY_RESTRICT w) noexcept {
        const size_t sub_n = width << 2;
        for (size_t block = 0; block < n; block += sub_n) {
            radix4_dif_aosoa_block(workspace + (block << 1), width, w);
        }
    }

    /**
     * execute macro DIF blocks depth-first to keep descendants cache-resident
     * @tparam F
     * @param workspace
     * @param n
     * @param width
     * @param num_stages
     * @param w
     * @param stages
     */
    template <typename F>
    inline void radix4_dif_aosoa_depth_first(F* HWY_RESTRICT workspace, const size_t n, const size_t width,
                                             const size_t num_stages, const F* HWY_RESTRICT w,
                                             const MacroTwiddleStage* HWY_RESTRICT stages) noexcept {
        workspace = static_cast<F*>(HWY_ASSUME_ALIGNED(workspace, HWY_ALIGNMENT));
        if (num_stages == 1) {
            radix4_dif_aosoa_inplace(workspace, n, width, w);
            return;
        }

        const size_t sub_n = width << 2;
        const size_t next_width = width >> 2;
        const F* HWY_RESTRICT next_w = w + stages[0].w_stride;
        for (size_t block = 0; block < n; block += sub_n) {
            F* HWY_RESTRICT block_workspace = workspace + (block << 1);
            radix4_dif_aosoa_block(block_workspace, width, w);

            if (num_stages == 2) {
                radix4_dif_aosoa_inplace(block_workspace, sub_n, next_width, next_w);
            } else {
                radix4_dif_aosoa_depth_first(block_workspace,
                                             sub_n, next_width, num_stages - 1,
                                             next_w, stages + 1);
            }
        }
    }

    /**
     * perform macro Cooley-Tukey DIF stages depth-first with compact twiddles
     * @tparam F
     * @param workspace
     * @param n
     * @param width
     * @param num_stages
     * @param w
     * @param stages
     */
    template <typename F>
    inline void radix4_dif_compact_aosoa_depth_first(F* HWY_RESTRICT workspace, const size_t n, const size_t width,
                                                     const size_t num_stages, const F* HWY_RESTRICT w,
                                                     const MacroTwiddleStage* HWY_RESTRICT stages) noexcept {
        workspace = static_cast<F*>(HWY_ASSUME_ALIGNED(workspace, HWY_ALIGNMENT));
        const size_t tile_width = stages[0].tile_width;
        if (tile_width == 0) {
            // use dense traversal for this stage and all smaller descendants
            radix4_dif_aosoa_depth_first(workspace, n, width, num_stages, w, stages);
            return;
        }
        const size_t sub_n = width << 2;
        for (size_t block = 0; block < n; block += sub_n) {
            F* HWY_RESTRICT block_workspace = workspace + (block << 1);
            radix4_dif_aosoa_block_range(block_workspace, width, tile_width, w);
            const F* HWY_RESTRICT coarse = w + 6 * (tile_width + 1);
            for (size_t begin = tile_width; begin < width; begin += tile_width, coarse += 6) {
                radix4_dif_aosoa_block_range<true>(block_workspace + 2 * begin, width, tile_width, w, coarse);
            }
            if (num_stages > 1) {
                radix4_dif_compact_aosoa_depth_first(block_workspace, sub_n, width >> 2, num_stages - 1,
                                                     w + stages[0].w_stride, stages + 1);
            }
        }
    }

    /**
     * perform a forward Stockham DIT radix-4 first pass on AoSoA
     * @tparam paired store butterflies t and t+4 together for radix4_width4_aosoa<true>
     * @tparam F
     * @param in_aosoa
     * @param out_aosoa
     * @param n
     */
    template <bool paired = false, typename F>
    inline void radix4_first_pass_aosoa(const F* HWY_RESTRICT in_aosoa, F* HWY_RESTRICT out_aosoa,
                                        const size_t n) noexcept {
        in_aosoa = static_cast<const F*>(HWY_ASSUME_ALIGNED(in_aosoa, HWY_ALIGNMENT));
        out_aosoa = static_cast<F*>(HWY_ASSUME_ALIGNED(out_aosoa, HWY_ALIGNMENT));

        static constexpr hn::ScalableTag<F> d;
        static constexpr size_t lanes = hn::MaxLanes(d);

        const size_t quarter_n = n >> 2;

        const size_t in_offset1 = n >> 1;
        const size_t in_offset2 = n;
        const size_t in_offset3 = in_offset1 + in_offset2;

        HWY_ASSUME(quarter_n >= lanes);
        HWY_ASSUME((quarter_n % lanes) == 0);

        for (size_t j = 0; j < quarter_n; j += lanes) {
            const F* HWY_RESTRICT in_shift = in_aosoa + (j << 1);

            const auto x0_r = hn::Load(d, in_shift);
            const auto x0_i = hn::Load(d, in_shift + lanes);
            const auto x2_r = hn::Load(d, in_shift + in_offset2);
            const auto x2_i = hn::Load(d, in_shift + in_offset2 + lanes);

            const auto t0_r = hn::Add(x0_r, x2_r);
            const auto t0_i = hn::Add(x0_i, x2_i);
            const auto t1_r = hn::Sub(x0_r, x2_r);
            const auto t1_i = hn::Sub(x0_i, x2_i);

            const auto x1_r = hn::Load(d, in_shift + in_offset1);
            const auto x1_i = hn::Load(d, in_shift + in_offset1 + lanes);
            const auto x3_r = hn::Load(d, in_shift + in_offset3);
            const auto x3_i = hn::Load(d, in_shift + in_offset3 + lanes);

            const auto t2_r = hn::Add(x1_r, x3_r);
            const auto t2_i = hn::Add(x1_i, x3_i);
            const auto t3_r = hn::Sub(x1_r, x3_r);
            const auto t3_i = hn::Sub(x1_i, x3_i);

            F* HWY_RESTRICT out_shift = out_aosoa + (j << 3);
            {
                const auto out0_r = hn::Add(t0_r, t2_r);
                const auto out2_r = hn::Sub(t0_r, t2_r);
                const auto out1_r = hn::Add(t1_r, t3_i);
                const auto out3_r = hn::Sub(t1_r, t3_i);

                hn::Vec<decltype(d)> r0, r1, r2, r3;
                transpose_4x4<paired>(d, out0_r, out1_r, out2_r, out3_r, r0, r1, r2, r3);

                hn::Store(r0, d, out_shift);
                hn::Store(r1, d, out_shift + 2 * lanes);
                hn::Store(r2, d, out_shift + 4 * lanes);
                hn::Store(r3, d, out_shift + 6 * lanes);
            }
            {
                const auto out0_i = hn::Add(t0_i, t2_i);
                const auto out2_i = hn::Sub(t0_i, t2_i);
                const auto out1_i = hn::Sub(t1_i, t3_r);
                const auto out3_i = hn::Add(t1_i, t3_r);

                hn::Vec<decltype(d)> i0, i1, i2, i3;
                transpose_4x4<paired>(d, out0_i, out1_i, out2_i, out3_i, i0, i1, i2, i3);

                hn::Store(i0, d, out_shift + lanes);
                hn::Store(i1, d, out_shift + 3 * lanes);
                hn::Store(i2, d, out_shift + 5 * lanes);
                hn::Store(i3, d, out_shift + 7 * lanes);
            }
        }
    }

    /**
     * perform a forward Stockham DIT radix-8 first pass on AoSoA
     * @tparam F
     * @param in_aosoa
     * @param out_aosoa
     * @param n
     */
    template <typename F>
    inline void radix8_first_pass_aosoa(const F* HWY_RESTRICT in_aosoa, F* HWY_RESTRICT out_aosoa,
                                        const size_t n) noexcept {
        in_aosoa = static_cast<const F*>(HWY_ASSUME_ALIGNED(in_aosoa, HWY_ALIGNMENT));
        out_aosoa = static_cast<F*>(HWY_ASSUME_ALIGNED(out_aosoa, HWY_ALIGNMENT));

        static constexpr hn::ScalableTag<F> d;
        static constexpr size_t lanes = hn::MaxLanes(d);
        static constexpr size_t vector_bytes = d.MaxBytes();

        const size_t eighth_n = n >> 3;

        const size_t in_offset1 = n >> 2;
        const size_t in_offset2 = n >> 1;
        const size_t in_offset3 = in_offset1 + in_offset2;
        const size_t in_offset4 = n;
        const size_t in_offset5 = in_offset1 + in_offset4;
        const size_t in_offset6 = in_offset2 + in_offset4;
        const size_t in_offset7 = in_offset1 + in_offset6;

        HWY_ASSUME(eighth_n >= lanes);
        HWY_ASSUME((eighth_n % lanes) == 0);
        if constexpr (vector_bytes == 32) {
            for (size_t j = 0; j < eighth_n; j += lanes) {
                const F* HWY_RESTRICT in_shift = in_aosoa + (j << 1);
                auto load = [&](const size_t offset, auto& r, auto& i) HWY_ATTR {
                    r = hn::Load(d, in_shift + offset);
                    i = hn::Load(d, in_shift + offset + lanes);
                };
                F* HWY_RESTRICT out_shift = out_aosoa + (j << 4);
                radix8_first_pass_low_live(d, load, out_shift,
                                           in_offset1, in_offset2, in_offset3, in_offset4,
                                           in_offset5, in_offset6, in_offset7);
            }
        } else {
            static constexpr F kInvSqrt2 = static_cast<F>(detail::twiddle::kInvSqrt2);
            const auto inv_sqrt2 = hn::Set(d, kInvSqrt2);
            for (size_t j = 0; j < eighth_n; j += lanes) {
                const F* HWY_RESTRICT in_shift = in_aosoa + (j << 1);

                hn::Vec<decltype(d)> y00_r, y00_i, y02_r, y02_i, y01_r, y01_i, y03_r, y03_i;
                {
                    hn::Vec<decltype(d)> a_r, a_i, b_r, b_i;

                    a_r = hn::Load(d, in_shift);
                    a_i = hn::Load(d, in_shift + lanes);
                    b_r = hn::Load(d, in_shift + in_offset4);
                    b_i = hn::Load(d, in_shift + in_offset4 + lanes);
                    const auto t0_r = hn::Add(a_r, b_r), t0_i = hn::Add(a_i, b_i);
                    const auto t1_r = hn::Sub(a_r, b_r), t1_i = hn::Sub(a_i, b_i);

                    a_r = hn::Load(d, in_shift + in_offset2);
                    a_i = hn::Load(d, in_shift + in_offset2 + lanes);
                    b_r = hn::Load(d, in_shift + in_offset6);
                    b_i = hn::Load(d, in_shift + in_offset6 + lanes);
                    const auto t2_r = hn::Add(a_r, b_r), t2_i = hn::Add(a_i, b_i);
                    const auto t3_r = hn::Sub(a_r, b_r), t3_i = hn::Sub(a_i, b_i);

                    y00_r = hn::Add(t0_r, t2_r);
                    y00_i = hn::Add(t0_i, t2_i);
                    y02_r = hn::Sub(t0_r, t2_r);
                    y02_i = hn::Sub(t0_i, t2_i);
                    y01_r = hn::Add(t1_r, t3_i);
                    y01_i = hn::Sub(t1_i, t3_r);
                    y03_r = hn::Sub(t1_r, t3_i);
                    y03_i = hn::Add(t1_i, t3_r);
                }

                hn::Vec<decltype(d)> y10_r, y10_i, y12_r, y12_i, y11_r, y11_i, y13_r, y13_i;
                {
                    hn::Vec<decltype(d)> a_r, a_i, b_r, b_i;

                    a_r = hn::Load(d, in_shift + in_offset1);
                    a_i = hn::Load(d, in_shift + in_offset1 + lanes);
                    b_r = hn::Load(d, in_shift + in_offset5);
                    b_i = hn::Load(d, in_shift + in_offset5 + lanes);
                    const auto u0_r = hn::Add(a_r, b_r), u0_i = hn::Add(a_i, b_i);
                    const auto u1_r = hn::Sub(a_r, b_r), u1_i = hn::Sub(a_i, b_i);

                    a_r = hn::Load(d, in_shift + in_offset3);
                    a_i = hn::Load(d, in_shift + in_offset3 + lanes);
                    b_r = hn::Load(d, in_shift + in_offset7);
                    b_i = hn::Load(d, in_shift + in_offset7 + lanes);
                    const auto u2_r = hn::Add(a_r, b_r), u2_i = hn::Add(a_i, b_i);
                    const auto u3_r = hn::Sub(a_r, b_r), u3_i = hn::Sub(a_i, b_i);

                    y10_r = hn::Add(u0_r, u2_r);
                    y10_i = hn::Add(u0_i, u2_i);
                    y12_r = hn::Sub(u0_r, u2_r);
                    y12_i = hn::Sub(u0_i, u2_i);
                    y11_r = hn::Add(u1_r, u3_i);
                    y11_i = hn::Sub(u1_i, u3_r);
                    y13_r = hn::Sub(u1_r, u3_i);
                    y13_i = hn::Add(u1_i, u3_r);
                }
                {
                    const auto v1_r = hn::Mul(hn::Add(y11_r, y11_i), inv_sqrt2);
                    const auto v1_i = hn::Mul(hn::Sub(y11_i, y11_r), inv_sqrt2);
                    y11_r = v1_r;
                    y11_i = v1_i;

                    const auto v2_r = y12_i;
                    const auto v2_i = hn::Neg(y12_r);
                    y12_r = v2_r;
                    y12_i = v2_i;

                    const auto v3_r = hn::Mul(hn::Sub(y13_i, y13_r), inv_sqrt2);
                    const auto v3_i = hn::Mul(hn::Neg(hn::Add(y13_r, y13_i)), inv_sqrt2);
                    y13_r = v3_r;
                    y13_i = v3_i;
                }
                F* HWY_RESTRICT out_shift = out_aosoa + (j << 4);
                {
                    const auto il_00 = hn::InterleaveLower(d, hn::Add(y00_r, y10_r), hn::Sub(y00_r, y10_r));
                    const auto il_01 = hn::InterleaveLower(d, hn::Add(y01_r, y11_r), hn::Sub(y01_r, y11_r));
                    const auto il_02 = hn::InterleaveLower(d, hn::Add(y02_r, y12_r), hn::Sub(y02_r, y12_r));
                    const auto il_03 = hn::InterleaveLower(d, hn::Add(y03_r, y13_r), hn::Sub(y03_r, y13_r));

                    hn::Vec<decltype(d)> r0, r1, r2, r3;
                    transpose_4x4(d, il_00, il_01, il_02, il_03, r0, r1, r2, r3);

                    hn::Store(r0, d, out_shift);
                    hn::Store(r1, d, out_shift + 2 * lanes);
                    hn::Store(r2, d, out_shift + 4 * lanes);
                    hn::Store(r3, d, out_shift + 6 * lanes);
                }
                {
                    const auto iu_00 = hn::InterleaveUpper(d, hn::Add(y00_r, y10_r), hn::Sub(y00_r, y10_r));
                    const auto iu_01 = hn::InterleaveUpper(d, hn::Add(y01_r, y11_r), hn::Sub(y01_r, y11_r));
                    const auto iu_02 = hn::InterleaveUpper(d, hn::Add(y02_r, y12_r), hn::Sub(y02_r, y12_r));
                    const auto iu_03 = hn::InterleaveUpper(d, hn::Add(y03_r, y13_r), hn::Sub(y03_r, y13_r));

                    hn::Vec<decltype(d)> r0, r1, r2, r3;
                    transpose_4x4(d, iu_00, iu_01, iu_02, iu_03, r0, r1, r2, r3);

                    hn::Store(r0, d, out_shift + 8 * lanes);
                    hn::Store(r1, d, out_shift + 10 * lanes);
                    hn::Store(r2, d, out_shift + 12 * lanes);
                    hn::Store(r3, d, out_shift + 14 * lanes);
                }
                {
                    const auto il_00 = hn::InterleaveLower(d, hn::Add(y00_i, y10_i), hn::Sub(y00_i, y10_i));
                    const auto il_01 = hn::InterleaveLower(d, hn::Add(y01_i, y11_i), hn::Sub(y01_i, y11_i));
                    const auto il_02 = hn::InterleaveLower(d, hn::Add(y02_i, y12_i), hn::Sub(y02_i, y12_i));
                    const auto il_03 = hn::InterleaveLower(d, hn::Add(y03_i, y13_i), hn::Sub(y03_i, y13_i));

                    hn::Vec<decltype(d)> i0, i1, i2, i3;
                    transpose_4x4(d, il_00, il_01, il_02, il_03, i0, i1, i2, i3);

                    hn::Store(i0, d, out_shift + lanes);
                    hn::Store(i1, d, out_shift + 3 * lanes);
                    hn::Store(i2, d, out_shift + 5 * lanes);
                    hn::Store(i3, d, out_shift + 7 * lanes);
                }
                {
                    const auto iu_00 = hn::InterleaveUpper(d, hn::Add(y00_i, y10_i), hn::Sub(y00_i, y10_i));
                    const auto iu_01 = hn::InterleaveUpper(d, hn::Add(y01_i, y11_i), hn::Sub(y01_i, y11_i));
                    const auto iu_02 = hn::InterleaveUpper(d, hn::Add(y02_i, y12_i), hn::Sub(y02_i, y12_i));
                    const auto iu_03 = hn::InterleaveUpper(d, hn::Add(y03_i, y13_i), hn::Sub(y03_i, y13_i));

                    hn::Vec<decltype(d)> i0, i1, i2, i3;
                    transpose_4x4(d, iu_00, iu_01, iu_02, iu_03, i0, i1, i2, i3);

                    hn::Store(i0, d, out_shift + 9 * lanes);
                    hn::Store(i1, d, out_shift + 11 * lanes);
                    hn::Store(i2, d, out_shift + 13 * lanes);
                    hn::Store(i3, d, out_shift + 15 * lanes);
                }
            }
        }
    }
}

HWY_AFTER_NAMESPACE();

#endif
