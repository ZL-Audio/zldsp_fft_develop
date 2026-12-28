#if defined(ZLDSP_FFT_KERNELS_SHARED_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef ZLDSP_FFT_KERNELS_SHARED_HPP_
#undef ZLDSP_FFT_KERNELS_SHARED_HPP_
#else
#define ZLDSP_FFT_KERNELS_SHARED_HPP_
#endif

#include <cstddef>

#include <hwy/highway.h>

#include "../common/structure.hpp"

HWY_BEFORE_NAMESPACE();

/**
 * kernels shared across vector widths
 */
namespace zldsp::fft::HWY_NAMESPACE::common::shared {
    /**
     * reverse mirrored RFFT bins
     * @tparam D vector tag type
     * @tparam V vector type
     * @param d vector tag
     * @param x block of bins in one component
     * @return vector in reverse bin order
     */
    template <typename D, typename V>
    HWY_INLINE V ZLDSP_FFT_VECTORCALL reverse_rfft_bins(D d, V x) noexcept {
        return hn::Reverse(d, x);
    }

    /**
     * store one complex vector in the Stockham last pass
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
        store_complex<is_forward>(d, out, r, i);
    }

    /**
     * transpose a 4x4 split tile into interleaved columns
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
     * use the fixed leaf width for the outer transpose loop when available
     * @param columns width computed from the leaf order
     * @param runtime_columns equivalent width obtained from the plan at runtime
     * @return number of columns before row padding
     */
    [[nodiscard]] inline constexpr size_t
    rfft_transpose_columns(const size_t columns, [[maybe_unused]] const size_t runtime_columns) noexcept {
        return columns;
    }

    /**
     * row stride in the 32-point CFFT component buffer
     * @tparam F scalar type
     */
    template <typename F>
    inline constexpr size_t kOrder5Stride = 8;

    /**
     * store two eight-bin rows of one component for the 32-point CFFT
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
        const auto lower0 = hn::InterleaveLower(d, z00, z10);
        const auto upper0 = hn::InterleaveUpper(d, z00, z10);
        const auto lower1 = hn::InterleaveLower(d, z01, z11);
        const auto upper1 = hn::InterleaveUpper(d, z01, z11);
        const auto lower2 = hn::InterleaveLower(d, z02, z12);
        const auto upper2 = hn::InterleaveUpper(d, z02, z12);
        const auto lower3 = hn::InterleaveLower(d, z03, z13);
        const auto upper3 = hn::InterleaveUpper(d, z03, z13);
        hn::StoreInterleaved4(lower0, lower1, lower2, lower3, d, out + index * kOrder5Stride<F>);
        hn::StoreInterleaved4(upper0, upper1, upper2, upper3, d, out + (index + 1) * kOrder5Stride<F>);
    }
}

HWY_AFTER_NAMESPACE();

#endif
