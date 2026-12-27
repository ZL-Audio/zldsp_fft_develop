#if defined(ZLDSP_FFT_COMMON_STOCKHAM_RADIX8_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef ZLDSP_FFT_COMMON_STOCKHAM_RADIX8_HPP_
#undef ZLDSP_FFT_COMMON_STOCKHAM_RADIX8_HPP_
#else
#define ZLDSP_FFT_COMMON_STOCKHAM_RADIX8_HPP_
#endif

#include <cstddef>
#include <type_traits>

#include <hwy/aligned_allocator.h>
#include <hwy/highway.h>

#include "target.hpp"
#include "twiddle_constants.hpp"

HWY_BEFORE_NAMESPACE();

namespace zldsp::fft::HWY_NAMESPACE::common {
    namespace hn = hwy::HWY_NAMESPACE;

    /**
     * run the first radix-8 pass on external input or a macro leaf
     * @tparam is_forward true for the forward transform
     * @tparam F scalar type
     * @tparam Ptr interleaved, split or aligned AoSoA input view
     * @param in complex input samples
     * @param out_aosoa aligned buffer of 2 * n scalars
     * @param n transform length in complex samples
     */
    template <bool is_forward, typename F, typename Ptr>
    inline void radix8_first_pass_fused_aosoa(Ptr in, F* HWY_RESTRICT out_aosoa, const size_t n) noexcept {
        out_aosoa = static_cast<F*>(HWY_ASSUME_ALIGNED(out_aosoa, HWY_ALIGNMENT));

        static constexpr hn::ScalableTag<F> d;
        static constexpr size_t lanes = hn::MaxLanes(d);

        const size_t eighth_n = n >> 3;

        // use scalar offsets so the runtime-order loop can shift pointers directly
        static constexpr bool aosoa = std::is_same_v<Ptr, AoSoAPtr<const F>>;
        const size_t in_offset1 = aosoa ? n >> 2 : Ptr::get_complex_offset(eighth_n);
        const size_t in_offset2 = aosoa ? n >> 1 : Ptr::get_complex_offset(n >> 2);
        const size_t in_offset3 = in_offset1 + in_offset2;
        const size_t in_offset4 = aosoa ? n : Ptr::get_complex_offset(n >> 1);
        const size_t in_offset5 = in_offset1 + in_offset4;
        const size_t in_offset6 = in_offset2 + in_offset4;
        const size_t in_offset7 = in_offset1 + in_offset6;

        HWY_ASSUME(eighth_n >= lanes);
        HWY_ASSUME((eighth_n % lanes) == 0);
        if constexpr (TargetKernels::kStreamRadix8) {
            static constexpr bool local_aos = kUseLaneLocalAoS<F, Ptr>;
            for (size_t j = 0; j < eighth_n; j += lanes) {
                const Ptr in_shift = in.advance_complex(j);
                auto load = [&](const size_t offset, auto& r, auto& i) HWY_ATTR {
                    load_first_pass_complex<is_forward, local_aos>(d, in_shift.shift(offset), r, i);
                };
                F* HWY_RESTRICT out_shift = out_aosoa + (j << 4);
                Kernels256::radix8_first_pass<local_aos>(d, load, out_shift, in_offset1, in_offset2, in_offset3,
                                                         in_offset4, in_offset5, in_offset6, in_offset7);
            }
        } else {
            static constexpr F kInvSqrt2 = static_cast<F>(detail::twiddle::kInvSqrt2);
            const auto inv_sqrt2 = hn::Set(d, kInvSqrt2);
            for (size_t j = 0; j < eighth_n; j += lanes) {
                const Ptr in_shift = in.advance_complex(j);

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
                TargetKernels::store_radix8_component(d, out_shift, y00_r, y01_r, y02_r, y03_r, y10_r, y11_r, y12_r,
                                                      y13_r);
                TargetKernels::store_radix8_component(d, out_shift + lanes, y00_i, y01_i, y02_i, y03_i, y10_i, y11_i,
                                                      y12_i, y13_i);
            }
        }
    }

    /**
     * run the first forward radix-8 pass on a macro leaf
     * @tparam F scalar type
     * @param in_aosoa aligned macro leaf in alternating real and imaginary vectors
     * @param out_aosoa aligned buffer of 2 * n scalars
     * @param n transform length in complex samples
     */
    template <typename F>
    inline void radix8_first_pass_aosoa(const F* HWY_RESTRICT in_aosoa, F* HWY_RESTRICT out_aosoa,
                                        const size_t n) noexcept {
        in_aosoa = static_cast<const F*>(HWY_ASSUME_ALIGNED(in_aosoa, HWY_ALIGNMENT));
        radix8_first_pass_fused_aosoa<true>(AoSoAPtr<const F>{in_aosoa}, out_aosoa, n);
    }
}

HWY_AFTER_NAMESPACE();

#endif
