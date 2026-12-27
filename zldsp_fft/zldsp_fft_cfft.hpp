#pragma once

#include <array>
#include <complex>
#include <concepts>
#include <cstddef>

#include "zldsp_fft_cfft-inl.hpp"

namespace zldsp::fft {
    /**
     * static-dispatch CFFT plan with caller-provided scratch
     * @tparam F float or double
     * @pre concurrent transforms require separate scratch and writable buffers
     * @pre when required, provide at least get_scratch_size() F elements aligned to kScratchAlignment bytes
     * @pre keep the entire scratch span disjoint from input and output, even in place
     * @note an empty span is valid when get_scratch_size() is zero
     */
    template <typename F>
    using CFFTPlan = HWY_STATIC_NAMESPACE::CFFTPlan<F>;

    /**
     * reusable CFFT with internal scratch for one transform at a time
     * @tparam F float or double
     * @note a round trip scales the input by n, where n = get_size()
     */
    template <typename F>
    class CFFT {
        using Complex = std::complex<F>;
        using SoA = std::array<F*, 2>;
        using ConstSoA = std::array<const F*, 2>;

        HWY_STATIC_NAMESPACE::CFFT<F> impl_;

    public:
        /**
         * prepare the CFFT plan and allocate its scratch
         * @param cfft_order base-2 logarithm of the complex sample count
         */
        explicit CFFT(const size_t cfft_order) : impl_(cfft_order) {
        }

        /**
         * get the transform length
         * @return number of complex samples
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
         * perform forward CFFT from AoS input to AoS output
         * @param in_buffer n complex samples
         * @param out_buffer n complex bins
         */
        void forward(const Complex* in_buffer, Complex* out_buffer) noexcept {
            impl_.forward(in_buffer, out_buffer);
        }

        /**
         * perform backward CFFT from AoS input to AoS output
         * @param in_buffer n complex bins
         * @param out_buffer n complex samples
         */
        void backward(const Complex* in_buffer, Complex* out_buffer) noexcept {
            impl_.backward(in_buffer, out_buffer);
        }

        /**
         * perform forward CFFT from AoS input to SoA output
         * @param in_buffer n complex samples
         * @param out_buffer real and imaginary planes of n values each
         */
        void forward(const Complex* in_buffer, SoA out_buffer) noexcept {
            impl_.forward(in_buffer, out_buffer);
        }

        /**
         * perform backward CFFT from AoS input to SoA output
         * @param in_buffer n complex bins
         * @param out_buffer real and imaginary planes of n values each
         */
        void backward(const Complex* in_buffer, SoA out_buffer) noexcept {
            impl_.backward(in_buffer, out_buffer);
        }

        /**
         * perform forward CFFT from SoA input to AoS output
         * @param in_buffer real and imaginary planes of n values each
         * @param out_buffer n complex bins
         */
        void forward(ConstSoA in_buffer, Complex* out_buffer) noexcept {
            impl_.forward(in_buffer, out_buffer);
        }

        /**
         * perform forward CFFT from mutable SoA input to AoS output
         * @param in_buffer real and imaginary planes of n values each
         * @param out_buffer n complex bins
         */
        void forward(std::same_as<SoA> auto in_buffer, Complex* out_buffer) noexcept {
            // constrained auto keeps braced {re, im} resolving to ConstSoA
            forward(ConstSoA{in_buffer[0], in_buffer[1]}, out_buffer);
        }

        /**
         * perform backward CFFT from SoA input to AoS output
         * @param in_buffer real and imaginary planes of n values each
         * @param out_buffer n complex samples
         */
        void backward(ConstSoA in_buffer, Complex* out_buffer) noexcept {
            impl_.backward(in_buffer, out_buffer);
        }

        /**
         * perform backward CFFT from mutable SoA input to AoS output
         * @param in_buffer real and imaginary planes of n values each
         * @param out_buffer n complex samples
         */
        void backward(std::same_as<SoA> auto in_buffer, Complex* out_buffer) noexcept {
            backward(ConstSoA{in_buffer[0], in_buffer[1]}, out_buffer);
        }

        /**
         * perform forward CFFT from SoA input to SoA output
         * @param in_buffer real and imaginary planes of n values each
         * @param out_buffer real and imaginary planes of n values each
         */
        void forward(ConstSoA in_buffer, SoA out_buffer) noexcept {
            impl_.forward(in_buffer, out_buffer);
        }

        /**
         * perform forward CFFT from mutable SoA input to SoA output
         * @param in_buffer real and imaginary planes of n values each
         * @param out_buffer real and imaginary planes of n values each
         */
        void forward(std::same_as<SoA> auto in_buffer, SoA out_buffer) noexcept {
            forward(ConstSoA{in_buffer[0], in_buffer[1]}, out_buffer);
        }

        /**
         * perform backward CFFT from SoA input to SoA output
         * @param in_buffer real and imaginary planes of n values each
         * @param out_buffer real and imaginary planes of n values each
         */
        void backward(ConstSoA in_buffer, SoA out_buffer) noexcept {
            impl_.backward(in_buffer, out_buffer);
        }

        /**
         * perform backward CFFT from mutable SoA input to SoA output
         * @param in_buffer real and imaginary planes of n values each
         * @param out_buffer real and imaginary planes of n values each
         */
        void backward(std::same_as<SoA> auto in_buffer, SoA out_buffer) noexcept {
            backward(ConstSoA{in_buffer[0], in_buffer[1]}, out_buffer);
        }
    };
}
