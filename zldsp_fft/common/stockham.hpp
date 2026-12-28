#if defined(ZLDSP_FFT_COMMON_STOCKHAM_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef ZLDSP_FFT_COMMON_STOCKHAM_HPP_
#undef ZLDSP_FFT_COMMON_STOCKHAM_HPP_
#else
#define ZLDSP_FFT_COMMON_STOCKHAM_HPP_
#endif

#include <cstddef>
#include <type_traits>
#include <utility>

#include <hwy/highway.h>

#include "init.hpp"
#include "kernel.hpp"
#include "stockham_radix4.hpp"
#include "stockham_radix8.hpp"

HWY_BEFORE_NAMESPACE();

namespace zldsp::fft::HWY_NAMESPACE::common {
    /**
     * two contiguous component planes and the twiddles for the paired RFFT last pass
     * @tparam F scalar type
     */
    template <typename F>
    struct StockhamRFFTInput {
        const F* data;
        const F* w;
    };

    /**
     * finish the radix-4 passes or stop one pass early for a paired RFFT
     * @tparam n transform length in complex samples
     * @tparam width butterfly positions per arm in the next pass
     * @tparam is_forward true for the forward transform
     * @tparam F scalar type
     * @tparam OutPtr output view or pointer to StockhamRFFTInput
     * @param current_in buffer read by the next pass
     * @param current_out alternate buffer for intermediate results
     * @param out final output or inputs for the paired last pass
     * @param w twiddles starting at the next pass
     */
    template <size_t n, size_t width, bool is_forward, typename F, typename OutPtr>
    HWY_INLINE void execute_stockham_fixed_tail(F* current_in, F* current_out, OutPtr out,
                                                const F* HWY_RESTRICT w) noexcept {
        static_assert(width <= n / 4);
        if constexpr (width == n / 16 && std::is_same_v<OutPtr, StockhamRFFTInput<F>*>) {
            static_assert(is_forward);
            // allow a vector load starting at bin one across the usual AoSoA block boundary
            common::radix4_aosoa<true>(current_in, current_out, n, width, w);
            *out = {current_out, w + stockham_w_stride<F>(width)};
        } else if constexpr (width == n / 4) {
            common::radix4_last_pass_fused_aosoa<is_forward>(current_in, out, n, width, w);
        } else {
            common::radix4_aosoa(current_in, current_out, n, width, w);
            execute_stockham_fixed_tail<n, width * 4, is_forward>(current_out, current_in, out,
                                                                  w + stockham_w_stride<F>(width));
        }
    }

    /**
     * run a fixed-order Stockham CFFT starting in the second workspace buffer
     * @tparam order fixed CFFT order, at least 6
     * @tparam is_forward true for the forward transform
     * @tparam F scalar type
     * @tparam InPtr interleaved or split input view
     * @tparam OutPtr output view or pointer to StockhamRFFTInput
     * @param in complex input samples
     * @param out final output or inputs for the paired last pass
     * @param workspace two aligned buffers of 2 * get_cfft_stride(n) scalars each
     * @param w twiddles in Stockham pass order
     */
    template <size_t order, bool is_forward, typename F, typename InPtr, typename OutPtr>
    HWY_INLINE void execute_stockham_cfft_fixed(InPtr in, OutPtr out, F* workspace, const F* HWY_RESTRICT w) noexcept {
        static_assert(order >= 6);
        static constexpr size_t n = static_cast<size_t>(1) << order;
        static constexpr size_t stride = get_cfft_stride<F>(n);

        F* const buffer0 = workspace;
        F* const buffer1 = workspace + 2 * stride;

        if constexpr (stockham_first_radix(order) == 4) {
            constexpr auto layout = kernels::fixed_radix4_layout<order, F, InPtr>();
            common::radix4_first_pass_fused_aosoa<is_forward, layout>(in, buffer1, n);
            common::radix4_width4_aosoa<layout>(buffer1, buffer0, n, w);
            execute_stockham_fixed_tail<n, 16, is_forward>(buffer0, buffer1, out, w + stockham_w_stride<F>(4));
        } else {
            common::radix8_first_pass_fused_aosoa<is_forward>(in, buffer1, n);
            common::radix4_aosoa(buffer1, buffer0, n, 8, w);
            execute_stockham_fixed_tail<n, 32, is_forward>(buffer0, buffer1, out, w + stockham_w_stride<F>(8));
        }
    }

    /**
     * run a fixed-order forward CFFT on one macro leaf
     * @tparam order fixed leaf order, at least 6
     * @tparam F scalar type
     * @param state plan supplying the leaf order and twiddles
     * @param macro_leaf aligned AoSoA input reused as scratch from the second pass
     * @param out split output row in the transpose tile
     * @param micro_workspace aligned buffer shared by successive leaves
     */
    template <size_t order, typename F>
    HWY_INLINE void execute_stockham_micro_fixed(const CFFTState<F>& state, F* HWY_RESTRICT macro_leaf, SoAPtr<F> out,
                                                 F* HWY_RESTRICT micro_workspace) noexcept {
        static_assert(order >= 6);
        static constexpr size_t n = static_cast<size_t>(1) << order;
        const F* HWY_RESTRICT w = state.micro_w.get();

        if constexpr (stockham_first_radix(order) == 4) {
            constexpr auto layout = kernels::fixed_radix4_layout<order, F, const F*>();
            common::radix4_first_pass_aosoa<layout>(macro_leaf, micro_workspace, n);
            common::radix4_width4_aosoa<layout>(micro_workspace, macro_leaf, n, w);
            execute_stockham_fixed_tail<n, 16, true>(macro_leaf, micro_workspace, out, w + stockham_w_stride<F>(4));
        } else {
            common::radix8_first_pass_aosoa(macro_leaf, micro_workspace, n);
            common::radix4_aosoa(micro_workspace, macro_leaf, n, 8, w);
            execute_stockham_fixed_tail<n, 32, true>(macro_leaf, micro_workspace, out, w + stockham_w_stride<F>(8));
        }
    }

    /**
     * run a forward CFFT on a macro leaf of runtime order
     * @tparam F scalar type
     * @param state plan supplying the leaf order and twiddles
     * @param macro_leaf aligned AoSoA input reused as scratch from the second pass
     * @param out split output row in the transpose tile
     * @param micro_workspace aligned buffer shared by successive leaves
     */
    template <typename F>
    HWY_INLINE void execute_stockham_micro_generic(const CFFTState<F>& state, F* HWY_RESTRICT macro_leaf, SoAPtr<F> out,
                                                   F* HWY_RESTRICT micro_workspace) noexcept {
        const size_t n = size_t{1} << state.micro_order;
        const F* HWY_RESTRICT w = state.micro_w.get();
        size_t width = stockham_first_radix(state.micro_order);
        if (width == 4) {
            constexpr auto layout = Radix4Layout::kNatural;
            common::radix4_first_pass_aosoa<layout>(macro_leaf, micro_workspace, n);
            common::radix4_width4_aosoa<layout>(micro_workspace, macro_leaf, n, w);
        } else {
            common::radix8_first_pass_aosoa(macro_leaf, micro_workspace, n);
            common::radix4_aosoa(micro_workspace, macro_leaf, n, width, w);
        }

        F* current_in = macro_leaf;
        F* current_out = micro_workspace;
        w += stockham_w_stride<F>(width);
        width *= 4;
        while (width < n / 4) {
            common::radix4_aosoa(current_in, current_out, n, width, w);
            w += stockham_w_stride<F>(width);
            width *= 4;
            std::swap(current_in, current_out);
        }
        common::radix4_last_pass_fused_aosoa<true>(current_in, out, n, width, w);
    }

    /**
     * dispatch a small kernel or run a Stockham CFFT
     * @note the RFFT can reuse a workspace half for input or output according to pass parity
     * @tparam is_forward true for the forward transform
     * @tparam F scalar type
     * @tparam InPtr interleaved or split input view
     * @tparam OutPtr interleaved or split output view
     * @param state plan without macro stages
     * @param in complex input samples
     * @param out complex output samples
     * @param workspace two aligned Stockham buffers, unused for orders below 6
     */
    template <bool is_forward, typename F, typename InPtr, typename OutPtr>
    HWY_INLINE void execute_stockham_cfft(const CFFTState<F>& state, InPtr in, OutPtr out, F* workspace) noexcept {
        const F* HWY_RESTRICT w = state.micro_w.get();
        switch (state.micro_order) {
        case 0: {
            common::execute_cfft_order_0<is_forward, F>(in, out);
            return;
        }
        case 1: {
            common::execute_cfft_order_1<is_forward, F>(in, out);
            return;
        }
        case 2: {
            common::execute_cfft_order_2<is_forward, F>(in, out);
            return;
        }
        case 3: {
            common::execute_cfft_order_3<is_forward, F>(in, out);
            return;
        }
        case 4: {
            common::execute_cfft_order_4<is_forward, F>(in, out, w, w + 3 * 4);
            return;
        }
        case 5: {
            common::execute_cfft_order_5<is_forward, F>(in, out, w, w + 3 * 8);
            return;
        }
        case 6:
            execute_stockham_cfft_fixed<6, is_forward>(in, out, workspace, w);
            return;
        case 7:
            execute_stockham_cfft_fixed<7, is_forward>(in, out, workspace, w);
            return;
        case 8:
            execute_stockham_cfft_fixed<8, is_forward>(in, out, workspace, w);
            return;
        case 9:
            execute_stockham_cfft_fixed<9, is_forward>(in, out, workspace, w);
            return;
        case 10:
            execute_stockham_cfft_fixed<10, is_forward>(in, out, workspace, w);
            return;
        case 11:
            execute_stockham_cfft_fixed<11, is_forward>(in, out, workspace, w);
            return;
        case 12:
            execute_stockham_cfft_fixed<12, is_forward>(in, out, workspace, w);
            return;
        case 13:
            execute_stockham_cfft_fixed<13, is_forward>(in, out, workspace, w);
            return;
        case 14:
            execute_stockham_cfft_fixed<14, is_forward>(in, out, workspace, w);
            return;
        default:
            break;
        }

        const size_t n = state.cfft_size;
        F* current_in = workspace;
        F* current_out = workspace + 2 * state.micro_stride;
        size_t width = stockham_first_radix(state.micro_order);
        if (width == 4) {
            constexpr auto layout = Radix4Layout::kNatural;
            common::radix4_first_pass_fused_aosoa<is_forward, layout>(in, current_out, n);
            common::radix4_width4_aosoa<layout>(current_out, current_in, n, w);
        } else {
            common::radix8_first_pass_fused_aosoa<is_forward>(in, current_out, n);
            common::radix4_aosoa(current_out, current_in, n, width, w);
        }

        w += stockham_w_stride<F>(width);
        width *= 4;
        while (width < n / 4) {
            common::radix4_aosoa(current_in, current_out, n, width, w);
            w += stockham_w_stride<F>(width);
            width *= 4;
            std::swap(current_in, current_out);
        }
        common::radix4_last_pass_fused_aosoa<is_forward>(current_in, out, n, width, w);
    }
}

HWY_AFTER_NAMESPACE();

#endif
