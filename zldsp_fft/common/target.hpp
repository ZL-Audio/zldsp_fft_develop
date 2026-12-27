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
     * allow a lane-local unpack when a later store or width-4 pass restores bin order
     * @tparam F scalar type
     * @tparam Ptr input view type
     */
    template <typename F, typename Ptr>
    inline constexpr bool kUseLaneLocalAoS = TargetKernels::kLaneLocalAoS && std::is_same_v<Ptr, AoSPtr<const F>>;

    /**
     * load the first pass in the lane order expected by its stores
     * @tparam is_forward false to exchange real and imaginary components
     * @tparam local_aos unpack within each 128-bit half
     * @tparam D vector tag type
     * @tparam Ptr input view type
     * @tparam V vector type
     * @param d vector tag
     * @param in first input sample
     * @param real receives the real vector in kernel order
     * @param imag receives the imaginary vector in kernel order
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
