#pragma once

#include <array>
#include <complex>
#include <concepts>
#include <cstddef>

#include "zldsp_fft_rfft-inl.hpp"

namespace zldsp::fft {
    /**
     * static-dispatch RFFT plan with caller-provided scratch
     * @tparam F float or double
     * @pre concurrent transforms require separate scratch and writable buffers
     * @pre provide at least get_scratch_size() F elements aligned to kScratchAlignment bytes
     * @pre keep the entire scratch span disjoint from input, output and the convolution spectrum, even in place
     */
    template <typename F>
    using RFFTPlan = HWY_STATIC_NAMESPACE::RFFTPlan<F>;

    /**
     * reusable RFFT with internal scratch for one transform at a time
     * @tparam F float or double
     * @note a round trip scales the input by n / 2, where n = get_size()
     * @note spectra include DC and Nyquist, whose imaginary parts are ignored on input
     */
    template <typename F>
    class RFFT {
        using Complex = std::complex<F>;
        using SoA = std::array<F*, 2>;
        using ConstSoA = std::array<const F*, 2>;

        HWY_STATIC_NAMESPACE::RFFT<F> impl_;

    public:
        /**
         * prepare the RFFT plan and allocate its scratch
         * @param rfft_order base-2 logarithm of the real sample count (order >= 1)
         */
        explicit RFFT(const size_t rfft_order) : impl_(rfft_order) {
        }

        /**
         * get the transform length
         * @return number of real samples
         */
        [[nodiscard]] size_t get_size() const noexcept {
            return impl_.get_size();
        }

        /**
         * get the transform order
         * @return base-2 logarithm of get_size()
         */
        [[nodiscard]] size_t get_order() const noexcept {
            return impl_.get_order();
        }

        /**
         * perform forward RFFT from real input to AoS output
         * @param in_buffer n real samples
         * @param out_buffer n / 2 + 1 complex bins
         */
        void forward(const F* in_buffer, Complex* out_buffer) noexcept {
            impl_.forward(in_buffer, out_buffer);
        }

        /**
         * perform forward RFFT from real input to SoA output
         * @param in_buffer n real samples
         * @param out_buffer real and imaginary planes of n / 2 + 1 bins each
         */
        void forward(const F* in_buffer, SoA out_buffer) noexcept {
            impl_.forward(in_buffer, out_buffer);
        }

        /**
         * perform backward RFFT from AoS input to real output
         * @param in_buffer n / 2 + 1 complex bins
         * @param out_buffer n real samples
         */
        void backward(const Complex* in_buffer, F* out_buffer) noexcept {
            impl_.backward(in_buffer, out_buffer);
        }

        /**
         * perform backward RFFT from SoA input to real output
         * @param in_buffer real and imaginary planes of n / 2 + 1 bins each
         * @param out_buffer n real samples
         */
        void backward(ConstSoA in_buffer, F* out_buffer) noexcept {
            impl_.backward(in_buffer, out_buffer);
        }

        /**
         * perform backward RFFT from mutable SoA input to real output
         * @param in_buffer real and imaginary planes of n / 2 + 1 bins each
         * @param out_buffer n real samples
         */
        void backward(std::same_as<SoA> auto in_buffer, F* out_buffer) noexcept {
            // constrained auto keeps braced {re, im} resolving to ConstSoA
            backward(ConstSoA{in_buffer[0], in_buffer[1]}, out_buffer);
        }

        /**
         * perform forward RFFT and write squared magnitudes
         * @param in_buffer n real samples
         * @param out_buffer n / 2 + 1 squared magnitudes
         */
        void forward_sqr_mag(const F* in_buffer, F* out_buffer) noexcept {
            impl_.forward_sqr_mag(in_buffer, out_buffer);
        }

        /**
         * apply circular convolution with an AoS spectrum
         * @param in_buffer n real samples
         * @param spectrum n / 2 + 1 complex gains
         * @param out_buffer n real samples scaled by n / 2
         */
        void convolve(const F* in_buffer, const Complex* spectrum, F* out_buffer) noexcept {
            impl_.convolve(in_buffer, spectrum, out_buffer);
        }

        /**
         * apply circular convolution with a SoA spectrum
         * @param in_buffer n real samples
         * @param spectrum real and imaginary planes of n / 2 + 1 gains each
         * @param out_buffer n real samples scaled by n / 2
         */
        void convolve(const F* in_buffer, ConstSoA spectrum, F* out_buffer) noexcept {
            impl_.convolve(in_buffer, spectrum, out_buffer);
        }

        /**
         * apply circular convolution with a real spectrum
         * @param in_buffer n real samples
         * @param spectrum n / 2 + 1 real gains
         * @param out_buffer n real samples scaled by n / 2
         */
        void convolve(const F* in_buffer, const F* spectrum, F* out_buffer) noexcept {
            impl_.convolve(in_buffer, spectrum, out_buffer);
        }
    };
}
