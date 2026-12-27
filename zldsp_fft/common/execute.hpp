#if defined(ZLDSP_FFT_COMMON_EXECUTE_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef ZLDSP_FFT_COMMON_EXECUTE_HPP_
#undef ZLDSP_FFT_COMMON_EXECUTE_HPP_
#else
#define ZLDSP_FFT_COMMON_EXECUTE_HPP_
#endif

#include <hwy/highway.h>

#include "hybrid.hpp"
#include "stockham.hpp"

HWY_BEFORE_NAMESPACE();

namespace zldsp::fft::HWY_NAMESPACE::common {
    /**
     * dispatch the CFFT to the Stockham or hybrid path
     * @tparam is_forward true for the forward transform
     * @tparam F scalar type
     * @tparam InPtr interleaved or split input view
     * @tparam OutPtr interleaved or split output view
     * @param state read-only CFFT plan
     * @param in input view of state.cfft_size complex values
     * @param out output view of state.cfft_size complex values
     * @param scratch aligned workspace of state.scratch_size or more elements, nullable for size zero
     */
    template <bool is_forward, typename F, typename InPtr, typename OutPtr>
    HWY_INLINE void execute_cfft(const CFFTState<F>& state, InPtr in, OutPtr out, F* scratch) noexcept {
        if (state.num_macro_stages == 0) {
            execute_stockham_cfft<is_forward>(state, in, out, scratch);
            return;
        }
        execute_hybrid_macro<is_forward>(state, in, scratch);
        dispatch_hybrid_tail<is_forward>(state, out, scratch);
    }
}

HWY_AFTER_NAMESPACE();

#endif
