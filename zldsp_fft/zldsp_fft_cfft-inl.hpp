#if defined(ZLDSP_FFT_CFFT_INL_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef ZLDSP_FFT_CFFT_INL_HPP_
#undef ZLDSP_FFT_CFFT_INL_HPP_
#else
#define ZLDSP_FFT_CFFT_INL_HPP_
#endif

#include <array>
#include <complex>
#include <concepts>
#include <cstddef>
#include <span>
#include <type_traits>

#include <hwy/highway.h>

#include "common/execute.hpp"
#include "common/init.hpp"

HWY_BEFORE_NAMESPACE();

namespace zldsp::fft::HWY_NAMESPACE {
    /**
     * read-only CFFT plan with caller-provided scratch
     * @tparam F float or double
     * @pre concurrent transforms require separate scratch and writable buffers
     * @pre when required, provide at least get_scratch_size() F elements aligned to kScratchAlignment bytes
     * @pre keep the entire scratch span disjoint from input and output, even in place
     * @note if get_scratch_size() is zero, an empty span needs no alignment
     * @note a round trip scales the input by n, where n = get_size()
     */
    template <typename F>
    class CFFTPlan {
        static_assert(std::is_same_v<F, float> || std::is_same_v<F, double>,
                      "zldsp::fft::CFFTPlan supports float and double");
        static_assert(!HWY_HAVE_SCALABLE, "zldsp::fft requires a fixed-width Highway target");

        using TargetTag = hwy::HWY_NAMESPACE::ScalableTag<F>;
        static constexpr size_t kTargetVectorBytes = TargetTag{}.MaxBytes();
        static_assert(kTargetVectorBytes == 16 || kTargetVectorBytes == 32,
                      "zldsp::fft requires a 128-bit or 256-bit Highway target");

        using Complex = std::complex<F>;
        using SoA = std::array<F*, 2>;
        using ConstSoA = std::array<const F*, 2>;

    private:
        common::CFFTState<F> state_;

    public:
        /**
         * required alignment in bytes when the plan uses scratch
         */
        static constexpr size_t kScratchAlignment = common::kScratchAlignment;

        /**
         * prepare the CFFT plan without allocating transform scratch
         * @param cfft_order base-2 logarithm of the complex sample count
         */
        explicit CFFTPlan(const size_t cfft_order) : state_(common::make_cfft_state<F>(cfft_order)) {
        }

        /**
         * get the transform length
         * @return number of complex samples
         */
        [[nodiscard]] size_t get_size() const noexcept {
            return state_.cfft_size;
        }

        /**
         * get the transform order
         * @return base-2 logarithm of get_size()
         */
        [[nodiscard]] size_t get_order() const noexcept {
            return state_.cfft_order;
        }

        /**
         * get the workspace required for one transform
         * @note debug builds check scratch size and alignment
         * @return minimum number of F elements, zero for orders 0 through 5
         */
        [[nodiscard]] size_t get_scratch_size() const noexcept {
            return state_.scratch_size;
        }

        /**
         * perform forward CFFT from AoS input to AoS output
         * @param in_buffer n complex samples
         * @param out_buffer n complex bins
         * @param scratch caller-provided workspace as specified by CFFTPlan
         */
        void forward(const Complex* in_buffer, Complex* out_buffer, std::span<F> scratch) const noexcept {
            execute<true>(common::make_aos(in_buffer), common::make_aos(out_buffer), scratch);
        }

        /**
         * perform backward CFFT from AoS input to AoS output
         * @param in_buffer n complex bins
         * @param out_buffer n complex samples
         * @param scratch caller-provided workspace as specified by CFFTPlan
         */
        void backward(const Complex* in_buffer, Complex* out_buffer, std::span<F> scratch) const noexcept {
            execute<false>(common::make_aos(in_buffer), common::make_aos(out_buffer), scratch);
        }

        /**
         * perform forward CFFT from AoS input to SoA output
         * @param in_buffer n complex samples
         * @param out_buffer real and imaginary planes of n values each
         * @param scratch caller-provided workspace as specified by CFFTPlan
         */
        void forward(const Complex* in_buffer, SoA out_buffer, std::span<F> scratch) const noexcept {
            execute<true>(common::make_aos(in_buffer), common::make_soa(out_buffer), scratch);
        }

        /**
         * perform backward CFFT from AoS input to SoA output
         * @param in_buffer n complex bins
         * @param out_buffer real and imaginary planes of n values each
         * @param scratch caller-provided workspace as specified by CFFTPlan
         */
        void backward(const Complex* in_buffer, SoA out_buffer, std::span<F> scratch) const noexcept {
            execute<false>(common::make_aos(in_buffer), common::make_soa(out_buffer), scratch);
        }

        /**
         * perform forward CFFT from SoA input to AoS output
         * @param in_buffer real and imaginary planes of n values each
         * @param out_buffer n complex bins
         * @param scratch caller-provided workspace as specified by CFFTPlan
         */
        void forward(ConstSoA in_buffer, Complex* out_buffer, std::span<F> scratch) const noexcept {
            execute<true>(common::make_soa(in_buffer), common::make_aos(out_buffer), scratch);
        }

        /**
         * perform forward CFFT from mutable SoA input to AoS output
         * @param in_buffer real and imaginary planes of n values each
         * @param out_buffer n complex bins
         * @param scratch caller-provided workspace as specified by CFFTPlan
         */
        void forward(std::same_as<SoA> auto in_buffer, Complex* out_buffer, std::span<F> scratch) const noexcept {
            // constrained auto keeps braced {re, im} resolving to ConstSoA
            forward(ConstSoA{in_buffer[0], in_buffer[1]}, out_buffer, scratch);
        }

        /**
         * perform backward CFFT from SoA input to AoS output
         * @param in_buffer real and imaginary planes of n values each
         * @param out_buffer n complex samples
         * @param scratch caller-provided workspace as specified by CFFTPlan
         */
        void backward(ConstSoA in_buffer, Complex* out_buffer, std::span<F> scratch) const noexcept {
            execute<false>(common::make_soa(in_buffer), common::make_aos(out_buffer), scratch);
        }

        /**
         * perform backward CFFT from mutable SoA input to AoS output
         * @param in_buffer real and imaginary planes of n values each
         * @param out_buffer n complex samples
         * @param scratch caller-provided workspace as specified by CFFTPlan
         */
        void backward(std::same_as<SoA> auto in_buffer, Complex* out_buffer, std::span<F> scratch) const noexcept {
            backward(ConstSoA{in_buffer[0], in_buffer[1]}, out_buffer, scratch);
        }

        /**
         * perform forward CFFT from SoA input to SoA output
         * @param in_buffer real and imaginary planes of n values each
         * @param out_buffer real and imaginary planes of n values each
         * @param scratch caller-provided workspace as specified by CFFTPlan
         */
        void forward(ConstSoA in_buffer, SoA out_buffer, std::span<F> scratch) const noexcept {
            execute<true>(common::make_soa(in_buffer), common::make_soa(out_buffer), scratch);
        }

        /**
         * perform forward CFFT from mutable SoA input to SoA output
         * @param in_buffer real and imaginary planes of n values each
         * @param out_buffer real and imaginary planes of n values each
         * @param scratch caller-provided workspace as specified by CFFTPlan
         */
        void forward(std::same_as<SoA> auto in_buffer, SoA out_buffer, std::span<F> scratch) const noexcept {
            forward(ConstSoA{in_buffer[0], in_buffer[1]}, out_buffer, scratch);
        }

        /**
         * perform backward CFFT from SoA input to SoA output
         * @param in_buffer real and imaginary planes of n values each
         * @param out_buffer real and imaginary planes of n values each
         * @param scratch caller-provided workspace as specified by CFFTPlan
         */
        void backward(ConstSoA in_buffer, SoA out_buffer, std::span<F> scratch) const noexcept {
            execute<false>(common::make_soa(in_buffer), common::make_soa(out_buffer), scratch);
        }

        /**
         * perform backward CFFT from mutable SoA input to SoA output
         * @param in_buffer real and imaginary planes of n values each
         * @param out_buffer real and imaginary planes of n values each
         * @param scratch caller-provided workspace as specified by CFFTPlan
         */
        void backward(std::same_as<SoA> auto in_buffer, SoA out_buffer, std::span<F> scratch) const noexcept {
            backward(ConstSoA{in_buffer[0], in_buffer[1]}, out_buffer, scratch);
        }

    private:
        /**
         * check scratch in debug builds and dispatch the CFFT
         * @tparam is_forward true for the forward transform
         * @tparam InPtr interleaved or split input view
         * @tparam OutPtr interleaved or split output view
         * @param in n complex inputs
         * @param out space for n complex outputs
         * @param scratch caller-provided workspace
         */
        template <bool is_forward, typename InPtr, typename OutPtr>
        void execute(InPtr in, OutPtr out, std::span<F> scratch) const noexcept {
            HWY_DASSERT(scratch.size() >= state_.scratch_size);
            HWY_DASSERT(state_.scratch_size == 0 || hwy::IsAligned(scratch.data(), kScratchAlignment));
            common::execute_cfft<is_forward>(state_, in, out, scratch.data());
        }
    };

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

    private:
        CFFTPlan<F> plan_;
        hwy::AlignedFreeUniquePtr<F[]> scratch_;

    public:
        /**
         * prepare the CFFT plan and allocate its scratch
         * @param cfft_order base-2 logarithm of the complex sample count
         */
        explicit CFFT(const size_t cfft_order) :
            plan_(cfft_order), scratch_(common::allocate_aligned<F>(plan_.get_scratch_size())) {
        }

        /**
         * get the transform length
         * @return number of complex samples
         */
        [[nodiscard]] size_t get_size() const noexcept {
            return plan_.get_size();
        }

        /**
         * get the transform order
         * @return base-2 logarithm of get_size()
         */
        [[nodiscard]] size_t get_order() const noexcept {
            return plan_.get_order();
        }

        /**
         * perform forward CFFT from AoS input to AoS output
         * @param in_buffer n complex samples
         * @param out_buffer n complex bins
         */
        void forward(const Complex* in_buffer, Complex* out_buffer) noexcept {
            plan_.forward(in_buffer, out_buffer, get_scratch());
        }

        /**
         * perform backward CFFT from AoS input to AoS output
         * @param in_buffer n complex bins
         * @param out_buffer n complex samples
         */
        void backward(const Complex* in_buffer, Complex* out_buffer) noexcept {
            plan_.backward(in_buffer, out_buffer, get_scratch());
        }

        /**
         * perform forward CFFT from AoS input to SoA output
         * @param in_buffer n complex samples
         * @param out_buffer real and imaginary planes of n values each
         */
        void forward(const Complex* in_buffer, SoA out_buffer) noexcept {
            plan_.forward(in_buffer, out_buffer, get_scratch());
        }

        /**
         * perform backward CFFT from AoS input to SoA output
         * @param in_buffer n complex bins
         * @param out_buffer real and imaginary planes of n values each
         */
        void backward(const Complex* in_buffer, SoA out_buffer) noexcept {
            plan_.backward(in_buffer, out_buffer, get_scratch());
        }

        /**
         * perform forward CFFT from SoA input to AoS output
         * @param in_buffer real and imaginary planes of n values each
         * @param out_buffer n complex bins
         */
        void forward(ConstSoA in_buffer, Complex* out_buffer) noexcept {
            plan_.forward(in_buffer, out_buffer, get_scratch());
        }

        /**
         * perform forward CFFT from mutable SoA input to AoS output
         * @param in_buffer real and imaginary planes of n values each
         * @param out_buffer n complex bins
         */
        void forward(std::same_as<SoA> auto in_buffer, Complex* out_buffer) noexcept {
            forward(ConstSoA{in_buffer[0], in_buffer[1]}, out_buffer);
        }

        /**
         * perform backward CFFT from SoA input to AoS output
         * @param in_buffer real and imaginary planes of n values each
         * @param out_buffer n complex samples
         */
        void backward(ConstSoA in_buffer, Complex* out_buffer) noexcept {
            plan_.backward(in_buffer, out_buffer, get_scratch());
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
            plan_.forward(in_buffer, out_buffer, get_scratch());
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
            plan_.backward(in_buffer, out_buffer, get_scratch());
        }

        /**
         * perform backward CFFT from mutable SoA input to SoA output
         * @param in_buffer real and imaginary planes of n values each
         * @param out_buffer real and imaginary planes of n values each
         */
        void backward(std::same_as<SoA> auto in_buffer, SoA out_buffer) noexcept {
            backward(ConstSoA{in_buffer[0], in_buffer[1]}, out_buffer);
        }

    private:
        [[nodiscard]] std::span<F> get_scratch() noexcept {
            return {scratch_.get(), plan_.get_scratch_size()};
        }
    };
}

HWY_AFTER_NAMESPACE();

#endif
