#if defined(ZLDSP_FFT_COMMON_HYBRID_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef ZLDSP_FFT_COMMON_HYBRID_HPP_
#undef ZLDSP_FFT_COMMON_HYBRID_HPP_
#else
#define ZLDSP_FFT_COMMON_HYBRID_HPP_
#endif

#include <algorithm>
#include <cstddef>

#include <hwy/highway.h>

#include "zldsp_fft_common_init.hpp"
#include "zldsp_fft_common_macro_dif.hpp"
#include "zldsp_fft_common_rfft.hpp"
#include "zldsp_fft_common_stockham.hpp"
#include "zldsp_fft_common_transpose.hpp"

HWY_BEFORE_NAMESPACE();

namespace zldsp::fft::HWY_NAMESPACE::common {
    namespace hn = hwy::HWY_NAMESPACE;

    // The smallest signed DIF path is -(1 + 4 + ... + P/4) = -(P-1)/3.
    [[nodiscard]] inline constexpr size_t first_shifted_hybrid_row(const size_t rows) noexcept {
        return rows - (rows - 1) / 3;
    }

    // Both traversals use the global output row for digit reversal and the signed DIF shift.
    template <size_t micro_order, typename F>
    HWY_INLINE void execute_hybrid_leaf(const CFFTState<F>& state, F* HWY_RESTRICT scratch,
                                       F* HWY_RESTRICT micro_workspace, const size_t columns,
                                       const size_t output_row, const size_t first_shifted_row,
                                       SoAPtr<F> dest) noexcept {
        const size_t macro_leaf_index = state.radix4_digit_reversal[output_row];
        F* HWY_RESTRICT macro_leaf = scratch + 2 * macro_leaf_index * columns;

        // Wrapped paths need leaf bin k+1 for column k. Start one position early in the padding.
        const bool shift = output_row >= first_shifted_row;
        dest.real -= shift;
        dest.imag -= shift;
        if constexpr (micro_order == 0) {
            execute_stockham_micro_generic(state, macro_leaf, dest, micro_workspace);
        } else {
            execute_stockham_micro_fixed<micro_order>(state, macro_leaf, dest, micro_workspace);
        }
        if (shift) {
            // Wrap bin zero to the final column.
            dest.real[columns] = dest.real[0];
            dest.imag[columns] = dest.imag[0];
        }
    }

    /**
     * execute micro CFFTs and tiled terminal transpose for the hybrid CFFT;
     * macro input and final transpose handle direction, so every leaf uses a forward micro FFT
     * @tparam micro_order compile-time leaf order, or 0 for runtime dispatch
     * @tparam is_forward
     * @tparam F
     * @tparam OutPtr
     * @param state
     * @param out
     * @param scratch [macro leaves] [tile real] [tile imag] [micro workspace shared by successive rows]
     * @param rfft_w forward post-processing weights when all rows fit in a single tile
     */
    template <size_t micro_order, bool is_forward, typename F, typename OutPtr>
    HWY_NOINLINE void execute_hybrid_tail(const CFFTState<F>& state, OutPtr out, F* HWY_RESTRICT scratch,
                                         const F* rfft_w) noexcept {
        static_assert(micro_order == 0 || (micro_order >= 8 && micro_order <= 11));
        const size_t micro_fft_size = [&]() {
            if constexpr (micro_order == 0) {
                return static_cast<size_t>(1) << state.micro_order;
            } else {
                return static_cast<size_t>(1) << micro_order;
            }
        }();
        static constexpr size_t padding = get_transpose_padding<F>();
        static_assert(padding > 0 && padding % hn::MaxLanes(hn::ScalableTag<F>()) == 0);
        const size_t micro_fft_size_padded = micro_fft_size + padding;
        const size_t first_shifted_row = first_shifted_hybrid_row(state.num_micro_ffts);

        static constexpr size_t kTransposeTileRows = kHybridTransposeTileRows;
        F* HWY_RESTRICT transpose_tile_r = scratch + 2 * state.macro_stride;
        F* HWY_RESTRICT transpose_tile_i = transpose_tile_r + state.transpose_tile_stride;
        F* HWY_RESTRICT micro_workspace = transpose_tile_i + state.transpose_tile_stride;
        const SoAPtr<F> tile{transpose_tile_r + padding, transpose_tile_i + padding};

        // process micro CFFTs one reusable transpose tile at a time
        for (size_t tile_row_begin = 0; tile_row_begin < state.num_micro_ffts; tile_row_begin += kTransposeTileRows) {
            const size_t tile_row_end = std::min<size_t>(tile_row_begin + kTransposeTileRows, state.num_micro_ffts);
            const size_t num_tile_rows = tile_row_end - tile_row_begin;

            // execute micro CFFTs in natural output-row order
            for (size_t tile_row = 0; tile_row < num_tile_rows; ++tile_row) {
                const size_t output_row = tile_row_begin + tile_row;
                execute_hybrid_leaf<micro_order>(state, scratch, micro_workspace, micro_fft_size, output_row,
                                                 first_shifted_row, tile.shift(tile_row * micro_fft_size_padded));
            }

            if constexpr (is_forward) {
                if (rfft_w != nullptr) {
                    HWY_DASSERT(num_tile_rows == state.num_micro_ffts);
                    transpose_rfft_single_tile<micro_order>(tile.real, tile.imag, out, micro_fft_size,
                                                            num_tile_rows, rfft_w);
                    return;
                }
            }
            transpose_hybrid_tile<is_forward>(state, tile.real, tile.imag, out, micro_fft_size,
                                              micro_fft_size_padded, tile_row_begin, num_tile_rows);
        }
    }

    inline constexpr size_t kRFFTPairedRows = 256;

    /**
     * Fuse the forward RFFT transpose and post-pass for 256 leaves. Two mirrored bands of H+1
     * rows fit in the existing split CFFT output workspace. Each leaf runs exactly once.
     */
    template <size_t micro_order, typename F, typename OutPtr>
    HWY_NOINLINE void execute_rfft_paired_tail(const CFFTState<F>& state, OutPtr out, F* HWY_RESTRICT scratch,
                                              SoAPtr<F> workspace, const F* HWY_RESTRICT w) noexcept {
        constexpr size_t rows = kRFFTPairedRows;
        constexpr size_t height = kRFFTBandRows;
        constexpr size_t first_shifted_row = first_shifted_hybrid_row(rows);
        constexpr size_t padding = get_transpose_padding<F>();
        static_assert(rows % (2 * height) == 0);
        const size_t columns = size_t{1} << (micro_order == 0 ? state.micro_order : micro_order);
        const size_t stride = columns + padding;
        HWY_DASSERT(state.num_micro_ffts == rows && 2 * (height + 1) * stride <= state.cfft_size);
        const auto a = workspace.shift(padding);
        const auto b = a.shift((height + 1) * stride);
        F* HWY_RESTRICT micro_workspace = scratch + 2 * state.macro_stride + 2 * state.transpose_tile_stride;
        const auto leaf = [&](const size_t row, SoAPtr<F> dest) HWY_ATTR {
            execute_hybrid_leaf<micro_order>(state, scratch, micro_workspace, columns, row,
                                             first_shifted_row, dest);
        };
        const auto copy_half = [&](SoAPtr<F> dest, SoAPtr<F> src) HWY_ATTR {
            std::copy_n(src.real, columns / 2, dest.real);
            std::copy_n(src.imag, columns / 2, dest.imag);
        };

        leaf(0, a);
        common::store_scalar<true>(out, a.real[0] + a.imag[0], F{0});
        common::store_scalar<true>(out.advance_complex(state.cfft_size), a.real[0] - a.imag[0], F{0});
        // Logical row P is row zero one column later, including the shared center bin.
        copy_half(b.shift(height * stride), a.shift(1));

        for (size_t t = 0; t < rows / 2; t += height) {
            const size_t u = rows - t - height;
            // A[j] holds row t+j and B[j] holds row u+j. Preserve only the halves
            // needed at the new A[0] and B[height] before reusing their old rows.
            if (t != 0) {
                copy_half(a.shift(columns / 2), a.shift(height * stride + columns / 2));
                copy_half(b.shift(height * stride), b);
            }
            HWY_UNROLL(1)
            for (size_t j = 1; j <= height; ++j) {
                leaf(t + j, a.shift(j * stride));
            }
            const bool last = u == t + height;
            if (last) {
                // The two bands meet at row P/2. A[height] has already computed B[0].
                copy_half(b.shift(columns / 2), a.shift(height * stride + columns / 2));
            }
            HWY_UNROLL(1)
            for (size_t j = last ? 1 : 0; j < height; ++j) {
                leaf(u + j, b.shift(j * stride));
            }
            transpose_rfft_band<micro_order>(a, b, t, out, columns, rows, w);
            transpose_rfft_band<micro_order>(b, a, u, out, columns, rows, w);
        }
    }

    /**
     * execute macro Cooley-Tukey DIF CFFT into the scratch workspace
     * @tparam is_forward
     * @tparam F
     * @tparam InPtr
     * @param state CFFT state with at least one macro stage
     * @param in
     * @param scratch aligned scratch of at least state.scratch_size elements
     */
    template <bool is_forward, typename F, typename InPtr>
    HWY_INLINE void execute_hybrid_macro(const CFFTState<F>& state, InPtr in, F* HWY_RESTRICT scratch) noexcept {
        static constexpr size_t vector_bytes = hn::ScalableTag<F>{}.MaxBytes();
        F* HWY_RESTRICT macro_workspace = scratch;
        const F* HWY_RESTRICT w = state.macro_w.get();
        if constexpr (vector_bytes == 32) {
            common::radix4_first_pass_dif_compact_aosoa<is_forward>(
                in, macro_workspace, state.cfft_size, w, state.macro_stages[0].tile_width);
        } else {
            common::radix4_first_pass_dif_fused_aosoa<is_forward>(in, macro_workspace, state.cfft_size, w);
        }
        w += state.macro_stages[0].w_stride;

        const size_t remaining_stages = state.num_macro_stages - 1;
        if (remaining_stages != 0) {
            const size_t width = state.cfft_size >> 4;
            if constexpr (vector_bytes == 32) {
                common::radix4_dif_compact_aosoa_depth_first(macro_workspace,
                                                             state.cfft_size, width, remaining_stages,
                                                             w, state.macro_stages.data() + 1);
            } else {
                common::radix4_dif_aosoa_depth_first(macro_workspace,
                                                     state.cfft_size, width, remaining_stages,
                                                     w, state.macro_stages.data() + 1);
            }
        }
    }

    // Specialize the common leaf orders and retain the runtime fallback for other cache sizes.
    template <typename Func>
    HWY_INLINE void dispatch_hybrid_order(const size_t micro_order, Func&& func) noexcept {
        switch (micro_order) {
        case 8:
            return func.template operator()<8>();
        case 9:
            return func.template operator()<9>();
        case 10:
            return func.template operator()<10>();
        case 11:
            return func.template operator()<11>();
        default:
            return func.template operator()<0>();
        }
    }

    /**
     * dispatch the hybrid CFFT tail after the macro pass has consumed the input
     * @tparam is_forward
     * @tparam F
     * @tparam OutPtr
     * @param state
     * @param out
     * @param scratch aligned scratch of at least state.scratch_size elements
     * @param rfft_w optional forward RFFT weights for the single-tile transpose
     */
    template <bool is_forward, typename F, typename OutPtr>
    HWY_INLINE void dispatch_hybrid_tail(const CFFTState<F>& state, OutPtr out, F* HWY_RESTRICT scratch,
                                        const F* rfft_w = nullptr) noexcept {
        dispatch_hybrid_order(state.micro_order, [&]<size_t micro_order>() HWY_ATTR {
            execute_hybrid_tail<micro_order, is_forward>(state, out, scratch, rfft_w);
        });
    }
}

HWY_AFTER_NAMESPACE();

#endif
