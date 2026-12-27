#if defined(ZLDSP_FFT_COMMON_MACRO_DIF_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef ZLDSP_FFT_COMMON_MACRO_DIF_HPP_
#undef ZLDSP_FFT_COMMON_MACRO_DIF_HPP_
#else
#define ZLDSP_FFT_COMMON_MACRO_DIF_HPP_
#endif

#include <cstddef>
#include <type_traits>

#include <hwy/highway.h>

#include "init.hpp"
#include "structure.hpp"
#include "target.hpp"

HWY_BEFORE_NAMESPACE();

namespace zldsp::fft::HWY_NAMESPACE::common {
    namespace hn = hwy::HWY_NAMESPACE;

    /**
     * load or reconstruct one arm's twiddle factor for a macro DIF butterfly
     * @tparam reconstruct multiply coarse and fine twiddle factors in registers
     * @tparam arm stored harmonic (1 or 2)
     * @tparam D vector tag type
     * @tparam F scalar type
     * @param d vector tag
     * @param w dense twiddles or SIMD-block fine factors
     * @param coarse four coarse scalars for the tile, when reconstructing
     * @param wr receives the real twiddle vector
     * @param wi receives the imaginary twiddle vector
     */
    template <bool reconstruct, size_t arm, typename D, typename F>
    HWY_INLINE void load_macro_dif_twiddle(D d, const F* HWY_RESTRICT w, const F* HWY_RESTRICT coarse, hn::Vec<D>& wr,
                                           hn::Vec<D>& wi) noexcept {
        static constexpr size_t lanes = hn::MaxLanes(d);
        static_assert(arm >= 1 && arm <= kMacroTwiddleHarmonics);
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
     * store the odd arms of a radix-4 DIF butterfly using one twiddle and its conjugate
     * @tparam reconstruct multiply coarse and fine twiddle factors in registers
     * @tparam D vector tag type
     * @tparam F scalar type
     * @param d vector tag
     * @param w dense twiddles or SIMD-block fine factors
     * @param coarse four coarse scalars for the tile, when reconstructing
     * @param t1_r real part of x0 - x2
     * @param t1_i imaginary part of x0 - x2
     * @param t3_r real part of x1 - x3
     * @param t3_i imaginary part of x1 - x3
     * @param out1 output vectors for digit +1
     * @param out3 output vectors for digit -1
     */
    template <bool reconstruct, typename D, typename F>
    HWY_INLINE void ZLDSP_FFT_VECTORCALL store_macro_dif_odd_arms(D d, const F* HWY_RESTRICT w,
                                                                  const F* HWY_RESTRICT coarse, const hn::Vec<D> t1_r,
                                                                  const hn::Vec<D> t1_i, const hn::Vec<D> t3_r,
                                                                  const hn::Vec<D> t3_i, F* HWY_RESTRICT out1,
                                                                  F* HWY_RESTRICT out3) noexcept {
        static constexpr size_t lanes = hn::MaxLanes(d);
        const auto y1_r = hn::Add(t1_r, t3_i);
        const auto y1_i = hn::Sub(t1_i, t3_r);
        hn::Vec<D> wr, wi;
        load_macro_dif_twiddle<reconstruct, 1>(d, w, coarse, wr, wi);
        const auto out1_r = hn::NegMulAdd(y1_i, wi, hn::Mul(y1_r, wr));
        const auto out1_i = hn::MulAdd(y1_i, wr, hn::Mul(y1_r, wi));
        hn::Store(out1_r, d, out1);
        hn::Store(out1_i, d, out1 + lanes);

        const auto y3_r = hn::Sub(t1_r, t3_i);
        const auto y3_i = hn::Add(t1_i, t3_r);
        // fold conjugation of the first harmonic into the signs of the wi terms
        const auto out3_r = hn::MulAdd(y3_i, wi, hn::Mul(y3_r, wr));
        const auto out3_i = hn::NegMulAdd(y3_r, wi, hn::Mul(y3_i, wr));
        hn::Store(out3_r, d, out3);
        hn::Store(out3_i, d, out3 + lanes);
    }

    /**
     * run part of the first DIF pass with the full node's arm spacing
     * @tparam is_forward true for the forward transform
     * @tparam reconstruct multiply coarse and fine twiddle factors in registers
     * @tparam F scalar type
     * @tparam Ptr interleaved or split input view
     * @param in input at the first butterfly position
     * @param out_aosoa aligned scratch at the first output position
     * @param n full node length in complex samples
     * @param count butterfly positions starting at the shifted pointers
     * @param w dense twiddles or SIMD-block fine factors
     * @param coarse four coarse scalars for the tile, when reconstructing
     */
    template <bool is_forward, bool reconstruct = false, typename F, typename Ptr>
    HWY_INLINE void radix4_first_pass_dif_fused_aosoa_range(Ptr in, F* HWY_RESTRICT out_aosoa, const size_t n,
                                                            const size_t count, const F* HWY_RESTRICT w,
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
            const Ptr in_shift = in.advance_complex(i);

            const F* HWY_RESTRICT w_shift = w + i * kMacroTwiddleScalars;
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
            store_macro_dif_odd_arms<reconstruct>(d, w_shift, coarse, t1_r, t1_i, t3_r, t3_i, out_shift + out_offset1,
                                                  out_shift + out_offset3);
        }
    }

    /**
     * run part of an in-place radix-4 DIF pass with the full node's arm spacing
     * @tparam reconstruct multiply coarse and fine twiddle factors in registers
     * @tparam F scalar type
     * @param workspace aligned AoSoA data at the first butterfly position
     * @param width distance between arms in complex samples
     * @param count butterfly positions starting at the shifted workspace
     * @param w dense twiddles or SIMD-block fine factors
     * @param coarse four coarse scalars for the tile, when reconstructing
     */
    template <bool reconstruct = false, typename F>
    HWY_INLINE void radix4_dif_aosoa_block_range(F* HWY_RESTRICT workspace, const size_t width, const size_t count,
                                                 const F* HWY_RESTRICT w,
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
            const F* HWY_RESTRICT w_shift = w + i * kMacroTwiddleScalars;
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
            store_macro_dif_odd_arms<reconstruct>(d, w_shift, coarse, t1_r, t1_i, t3_r, t3_i, data_shift + offset1,
                                                  data_shift + offset3);
        }
    }

    /**
     * process a radix-4 DIF node in leaf-sized segments, then visit its children depth-first
     * @tparam is_forward false to swap components on input at the root
     * @tparam Ptr root input view or std::nullptr_t for descendants
     * @tparam F scalar type
     * @param in root input, or nullptr for in-place descendants
     * @param workspace aligned AoSoA storage for this node and its children
     * @param leaves number of micro CFFTs in this node
     * @param leaf_size complex samples per leaf
     * @param w twiddles starting at this stage
     * @param stages layouts starting at this stage
     */
    template <bool is_forward, typename Ptr, typename F>
    inline void radix4_segmented_dif(Ptr in, F* HWY_RESTRICT workspace, const size_t leaves, const size_t leaf_size,
                                     const F* HWY_RESTRICT w, const MacroTwiddleStage* HWY_RESTRICT stages) noexcept {
        workspace = static_cast<F*>(HWY_ASSUME_ALIGNED(workspace, HWY_ALIGNMENT));
        const size_t arm_leaves = leaves / 4;
        const size_t width = arm_leaves * leaf_size;
        const auto range = [&]<bool reconstruct>(const size_t begin, const size_t count, const F* fine, const F* coarse)
                               HWY_ATTR {
                                   F* const dest = workspace + 2 * begin;
                                   if constexpr (std::is_same_v<Ptr, std::nullptr_t>) {
                                       radix4_dif_aosoa_block_range<reconstruct>(dest, width, count, fine, coarse);
                                   } else {
                                       radix4_first_pass_dif_fused_aosoa_range<is_forward, reconstruct>(
                                           in.advance_complex(begin), dest, leaves * leaf_size, count, fine, coarse);
                                   }
                               };

        if (!TargetKernels::kCompactMacroTwiddles || stages->tile_width == 0) {
            for (size_t begin = 0; begin < width; begin += leaf_size) {
                range.template operator()<false>(begin, leaf_size, w + kMacroTwiddleScalars * begin, nullptr);
            }
        } else {
            // only the first tile of the node has unit coarse factors, even across leaf boundaries
            const size_t tile = stages->tile_width;
            HWY_DASSERT(leaf_size % tile == 0);
            range.template operator()<false>(0, tile, w, nullptr);
            const F* coarse = w + kMacroTwiddleScalars * tile;
            for (size_t begin = 0; begin < width; begin += leaf_size) {
                for (size_t col = begin == 0 ? tile : 0; col < leaf_size; col += tile) {
                    coarse += kMacroTwiddleScalars;
                    // load both complex factors once per tile so AVX2 can hoist the broadcasts
                    const F factors[] = {coarse[0], coarse[1], coarse[2], coarse[3]};
                    range.template operator()<true>(begin + col, tile, w, factors);
                }
            }
        }

        if (arm_leaves > 1) {
            for (size_t arm = 0; arm < 4; ++arm) {
                radix4_segmented_dif<true>(nullptr, workspace + 2 * arm * width, arm_leaves, leaf_size,
                                           w + stages->w_stride, stages + 1);
            }
        }
    }
}

HWY_AFTER_NAMESPACE();

#endif
