#if defined(ZLDSP_FFT_COMMON_TARGET_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef ZLDSP_FFT_COMMON_TARGET_HPP_
#undef ZLDSP_FFT_COMMON_TARGET_HPP_
#else
#define ZLDSP_FFT_COMMON_TARGET_HPP_
#endif

#include <type_traits>

#include <hwy/highway.h>

#include "../kernels/simd128.hpp"
#include "../kernels/simd256.hpp"
#include "../kernels/neon.hpp"

HWY_BEFORE_NAMESPACE();

namespace zldsp::fft::HWY_NAMESPACE::common {
#if HWY_ARCH_ARM_A64 && HWY_TARGET_IS_NEON && HWY_REGISTERS >= 32
    using TargetKernels = KernelsNEON;
#elif HWY_MAX_BYTES == 32
    using TargetKernels = Kernels256;
#else
    using TargetKernels = Kernels128;
#endif

    /**
     * whether the first pass can use a lane-local AoS unpack and compensate in its stores or the width-4 pass
     * @tparam F
     * @tparam Ptr
     */
    template <typename F, typename Ptr>
    inline constexpr bool kUseLaneLocalAoS = TargetKernels::kLaneLocalAoS && std::is_same_v<Ptr, AoSPtr<const F>>;

    /**
     * load complex numbers for the first pass, optionally using a lane-local AoS unpack
     * @tparam is_forward
     * @tparam local_aos
     * @tparam D
     * @tparam Ptr
     * @tparam V
     * @param d
     * @param in
     * @param real
     * @param imag
     */
    template <bool is_forward, bool local_aos, typename D, typename Ptr, typename V>
    HWY_INLINE void load_first_pass_complex(D d, Ptr in, V& real, V& imag) noexcept {
        if constexpr (local_aos) {
            Kernels256::load_lane_local_aos<is_forward>(d, in, real, imag);
        } else {
            load_complex<is_forward>(d, in, real, imag);
        }
    }
}

HWY_AFTER_NAMESPACE();

#endif
