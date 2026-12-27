#if defined(ZLDSP_FFT_RFFT_INL_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef ZLDSP_FFT_RFFT_INL_HPP_
#undef ZLDSP_FFT_RFFT_INL_HPP_
#else
#define ZLDSP_FFT_RFFT_INL_HPP_
#endif

#include <array>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>

#include <hwy/highway.h>

#include "common/execute.hpp"
#include "common/init.hpp"
#include "common/rfft.hpp"
#include "common/stockham_rfft.hpp"

HWY_BEFORE_NAMESPACE();

namespace zldsp::fft::HWY_NAMESPACE {
    /**
     * read-only RFFT plan with caller-provided scratch
     * @tparam F float or double
     * @pre concurrent transforms require separate scratch and writable buffers
     * @pre provide at least get_scratch_size() F elements aligned to kScratchAlignment bytes
     * @pre keep the entire scratch span disjoint from input, output and the convolution spectrum, even in place
     * @note a round trip scales the input by n / 2, where n = get_size()
     * @note spectra include DC and Nyquist, whose imaginary parts are ignored on input
     */
    template <typename F>
    class RFFTPlan {
        static_assert(std::is_same_v<F, float> || std::is_same_v<F, double>,
                      "zldsp::fft::RFFTPlan supports float and double");
        static_assert(!HWY_HAVE_SCALABLE, "zldsp::fft requires a fixed-width Highway target");

        using TargetTag = hwy::HWY_NAMESPACE::ScalableTag<F>;
        static constexpr size_t kTargetVectorBytes = TargetTag{}.MaxBytes();
        static_assert(kTargetVectorBytes == 16 || kTargetVectorBytes == 32,
                      "zldsp::fft requires a 128-bit or 256-bit Highway target");

        using Complex = std::complex<F>;
        using SoA = std::array<F*, 2>;
        using ConstSoA = std::array<const F*, 2>;
        using PairedStockhamFlag =
            std::conditional_t<common::TargetKernels::kPairedStockhamRFFT, bool, std::false_type>;

        /**
         * offsets of the real and imaginary planes in scratch, in F elements
         */
        struct ScratchSoA {
            size_t real = 0;
            size_t imag = 0;
        };

    private:
#ifdef ZLDSP_EXPERIMENT_RUNTIME_OUTPUT_REUSE
        bool reuse_outputs_ = true;
#else
        static constexpr bool reuse_outputs_ = true;
#endif
        common::CFFTState<F> state_;
        size_t rfft_size_;
        hwy::AlignedFreeUniquePtr<const F[]> rfft_w_;
        ScratchSoA forward_cfft_output_;
        ScratchSoA backward_cfft_input_;
        size_t scratch_size_ = 0;
        [[no_unique_address]] PairedStockhamFlag paired_stockham_{};
        [[no_unique_address]] PairedStockhamFlag paired_stockham_sqr_mag_{};

    public:
        /**
         * required alignment in bytes for the scratch buffer
         */
        static constexpr size_t kScratchAlignment = common::kScratchAlignment;

#ifdef ZLDSP_EXPERIMENT_RUNTIME_OUTPUT_REUSE
        /**
         * select output reuse before sharing the plan
         * @param enabled allow transforms to reuse output buffers for intermediate results
         */
        void set_experiment_output_reuse(const bool enabled) noexcept {
            reuse_outputs_ = enabled;
        }
#endif

        /**
         * prepare the RFFT plan without allocating transform scratch
         * @param rfft_order base-2 logarithm of the real sample count (order >= 1)
         */
        explicit RFFTPlan(const size_t rfft_order) : RFFTPlan(rfft_order, common::get_hybrid_order_thresholds<F>()) {
        }

    private:
        /**
         * plan the packed CFFT and place its intermediate buffers in scratch
         * @param rfft_order base-2 logarithm of the real sample count (order >= 1)
         * @param thresholds maximum leaf order and first hybrid order
         */
        RFFTPlan(const size_t rfft_order, const std::pair<size_t, size_t> thresholds) :
            state_(common::make_cfft_state<F>(rfft_order - 1, thresholds)), rfft_size_(size_t{1} << rfft_order) {
            if (state_.cfft_order < 6) {
                forward_cfft_output_ = {0, state_.cfft_size};
                backward_cfft_input_ = forward_cfft_output_;
                scratch_size_ = 2 * state_.cfft_size;
            } else if (state_.num_macro_stages == 0) {
                // the first pass writes buffer 1, so pass parity selects the free buffer
                if (common::stockham_num_passes(state_.micro_order) % 2 == 0) {
                    forward_cfft_output_ = {0, state_.micro_stride};
                } else {
                    forward_cfft_output_ = {2 * state_.micro_stride, 3 * state_.micro_stride};
                }
                backward_cfft_input_ = {0, state_.micro_stride};
                scratch_size_ = state_.scratch_size;
                if constexpr (common::TargetKernels::kPairedStockhamRFFT) {
                    paired_stockham_ = common::use_paired_stockham_rfft<F>(state_.cfft_order, thresholds.second);
                    if (paired_stockham_) {
                        // squared magnitudes benefit consistently only at the last order before the hybrid path
                        paired_stockham_sqr_mag_ = state_.cfft_order + 1 == thresholds.second;
                        scratch_size_ += 2 * common::paired_stockham_step<F>(state_.cfft_size);
                    }
                }
            } else {
                const size_t rfft_workspace_stride = state_.cfft_size + common::get_cache_color_padding<F>();
                const size_t rfft_workspace =
                    common::align_scratch_count<F>(state_.scratch_size) + common::get_cache_color_padding<F>();
                forward_cfft_output_ = {rfft_workspace, rfft_workspace + rfft_workspace_stride};
                backward_cfft_input_ = forward_cfft_output_;
                scratch_size_ = rfft_workspace + 2 * rfft_workspace_stride;
            }
            hwy::AlignedFreeUniquePtr<F[]> rfft_w;
            common::generate_rfft_pre_post_w(state_.cfft_order, rfft_w, paired_stockham_);
            rfft_w_ = std::move(rfft_w);
        }

    public:
        /**
         * get the transform length
         * @return number of real samples
         */
        [[nodiscard]] size_t get_size() const noexcept {
            return rfft_size_;
        }

        /**
         * get the transform order
         * @return base-2 logarithm of get_size()
         */
        [[nodiscard]] size_t get_order() const noexcept {
            return state_.cfft_order + 1;
        }

        /**
         * get the workspace required for one transform
         * @note debug builds check scratch size and alignment
         * @return minimum number of F elements
         */
        [[nodiscard]] size_t get_scratch_size() const noexcept {
            return scratch_size_;
        }

        /**
         * perform forward RFFT from real input to AoS output
         * @param in_buffer n real samples
         * @param out_buffer n / 2 + 1 complex bins
         * @param scratch caller-provided workspace as specified by RFFTPlan
         */
        void forward(const F* in_buffer, Complex* out_buffer, std::span<F> scratch) const noexcept {
            execute_forward(in_buffer, common::make_aos(out_buffer), scratch);
        }

        /**
         * perform forward RFFT from real input to SoA output
         * @param in_buffer n real samples
         * @param out_buffer real and imaginary planes of n / 2 + 1 bins each
         * @param scratch caller-provided workspace as specified by RFFTPlan
         */
        void forward(const F* in_buffer, SoA out_buffer, std::span<F> scratch) const noexcept {
            execute_forward(in_buffer, common::make_soa(out_buffer), scratch);
        }

        /**
         * perform backward RFFT from AoS input to real output
         * @param in_buffer n / 2 + 1 complex bins
         * @param out_buffer n real samples
         * @param scratch caller-provided workspace as specified by RFFTPlan
         */
        void backward(const Complex* in_buffer, F* out_buffer, std::span<F> scratch) const noexcept {
            execute_backward(common::make_aos(in_buffer), out_buffer, scratch);
        }

        /**
         * perform backward RFFT from SoA input to real output
         * @param in_buffer real and imaginary planes of n / 2 + 1 bins each
         * @param out_buffer n real samples
         * @param scratch caller-provided workspace as specified by RFFTPlan
         */
        void backward(ConstSoA in_buffer, F* out_buffer, std::span<F> scratch) const noexcept {
            execute_backward(common::make_soa(in_buffer), out_buffer, scratch);
        }

        /**
         * perform backward RFFT from mutable SoA input to real output
         * @param in_buffer real and imaginary planes of n / 2 + 1 bins each
         * @param out_buffer n real samples
         * @param scratch caller-provided workspace as specified by RFFTPlan
         */
        void backward(std::same_as<SoA> auto in_buffer, F* out_buffer, std::span<F> scratch) const noexcept {
            // constrained auto keeps braced {re, im} resolving to ConstSoA
            backward(ConstSoA{in_buffer[0], in_buffer[1]}, out_buffer, scratch);
        }

        /**
         * perform forward RFFT and write squared magnitudes
         * @param in_buffer n real samples
         * @param out_buffer n / 2 + 1 squared magnitudes
         * @param scratch caller-provided workspace as specified by RFFTPlan
         */
        void forward_sqr_mag(const F* in_buffer, F* out_buffer, std::span<F> scratch) const noexcept {
            execute_forward(in_buffer, out_buffer, scratch);
        }

        /**
         * apply circular convolution with an AoS spectrum
         * @param in_buffer n real samples
         * @param spectrum n / 2 + 1 complex gains
         * @param out_buffer n real samples scaled by n / 2
         * @param scratch caller-provided workspace as specified by RFFTPlan
         */
        void convolve(const F* in_buffer, const Complex* spectrum, F* out_buffer, std::span<F> scratch) const noexcept {
            execute_convolve(in_buffer, common::make_aos(spectrum), out_buffer, scratch);
        }

        /**
         * apply circular convolution with a SoA spectrum
         * @param in_buffer n real samples
         * @param spectrum real and imaginary planes of n / 2 + 1 gains each
         * @param out_buffer n real samples scaled by n / 2
         * @param scratch caller-provided workspace as specified by RFFTPlan
         */
        void convolve(const F* in_buffer, ConstSoA spectrum, F* out_buffer, std::span<F> scratch) const noexcept {
            execute_convolve(in_buffer, common::make_soa(spectrum), out_buffer, scratch);
        }

        /**
         * apply circular convolution with a real spectrum
         * @param in_buffer n real samples
         * @param spectrum n / 2 + 1 real gains
         * @param out_buffer n real samples scaled by n / 2
         * @param scratch caller-provided workspace as specified by RFFTPlan
         */
        void convolve(const F* in_buffer, const F* spectrum, F* out_buffer, std::span<F> scratch) const noexcept {
            execute_convolve(in_buffer, spectrum, out_buffer, scratch);
        }

    private:
        /**
         * check workspace size and alignment in debug builds
         * @param scratch caller-provided workspace
         * @return scratch base pointer
         */
        [[nodiscard]] F* check_scratch(const std::span<F> scratch) const noexcept {
            HWY_DASSERT(scratch.size() >= scratch_size_);
            HWY_DASSERT(hwy::IsAligned(scratch.data(), kScratchAlignment));
            return scratch.data();
        }

        /**
         * locate a split buffer in scratch
         * @param scratch workspace base pointer
         * @param offsets real and imaginary offsets in F elements
         * @return view of the two planes
         */
        [[nodiscard]] static common::SoAPtr<F> at(F* scratch, const ScratchSoA offsets) noexcept {
            return common::make_soa<F>({scratch + offsets.real, scratch + offsets.imag});
        }

        /**
         * check whether two scalar ranges overlap
         * @param a start of the first range
         * @param a_count number of F elements in the first range
         * @param b start of the second range
         * @param b_count number of F elements in the second range
         * @return true on overlap or address overflow
         */
        [[nodiscard]] static bool buffers_overlap(const F* a, const size_t a_count, const F* b,
                                                  const size_t b_count) noexcept {
            constexpr auto max_address = std::numeric_limits<std::uintptr_t>::max();
            if (a_count > max_address / sizeof(F) || b_count > max_address / sizeof(F)) {
                return true;
            }
            const auto a_begin = reinterpret_cast<std::uintptr_t>(a);
            const auto b_begin = reinterpret_cast<std::uintptr_t>(b);
            const auto a_bytes = static_cast<std::uintptr_t>(a_count) * sizeof(F);
            const auto b_bytes = static_cast<std::uintptr_t>(b_count) * sizeof(F);
            if (a_bytes > max_address - a_begin || b_bytes > max_address - b_begin) {
                return true;
            }
            return a_begin < b_begin + b_bytes && b_begin < a_begin + a_bytes;
        }

        /**
         * check whether the hybrid tail can write directly to the output
         * @tparam OutPtr complex spectrum or F* for squared magnitudes
         * @param in real input samples
         * @param out spectrum or squared magnitudes from DC through Nyquist
         * @return true if the layout and overlap allow direct stores
         */
        template <typename OutPtr>
        [[nodiscard]] bool can_use_hybrid_forward_tail(const F* in, OutPtr out) const noexcept {
            // the macro pass consumes all input before the fused transpose writes any output
            // keep the split workspace for overlapping complex buffers on larger transforms
            const bool fused = state_.num_micro_ffts <= common::kHybridTransposeTileRows ||
                state_.num_micro_ffts == common::kRFFTPairedRows;
            if constexpr (std::is_same_v<OutPtr, F*>) {
                return true;
            } else if constexpr (std::is_same_v<OutPtr, common::SoAPtr<F>>) {
                const size_t bins = state_.cfft_size + 1;
                if (buffers_overlap(out.real, bins, out.imag, bins)) {
                    return false;
                }
                return fused ||
                    (!buffers_overlap(in, rfft_size_, out.real, bins) &&
                     !buffers_overlap(in, rfft_size_, out.imag, bins));
            } else {
                return fused || !buffers_overlap(in, rfft_size_, out.interleaved, rfft_size_ + 2);
            }
        }

        /**
         * check whether the input spectrum overlaps the real output
         * @tparam InPtr interleaved or split spectrum view
         * @param in bins from DC through Nyquist
         * @param out real output samples
         * @return true if the spectrum overlaps the output
         */
        template <typename InPtr>
        [[nodiscard]] bool backward_buffers_overlap(InPtr in, const F* out) const noexcept {
            if constexpr (std::is_same_v<InPtr, common::SoAPtr<const F>>) {
                return buffers_overlap(in.real, state_.cfft_size + 1, out, rfft_size_) ||
                    buffers_overlap(in.imag, state_.cfft_size + 1, out, rfft_size_);
            } else {
                return buffers_overlap(in.interleaved, rfft_size_ + 2, out, rfft_size_);
            }
        }

        /**
         * fuse the spectral product with conversion between the two packed CFFTs
         * @tparam SpectrumPtr interleaved, split or real spectrum view
         * @param in real input samples
         * @param spectrum filter gains from DC through Nyquist
         * @param out real output samples
         * @param scratch caller-provided workspace
         */
        template <typename SpectrumPtr>
        void execute_convolve(const F* in, SpectrumPtr spectrum, F* out, const std::span<F> scratch) const noexcept {
            F* data = check_scratch(scratch);
            const auto forward_cfft_output = at(data, forward_cfft_output_);
            const auto backward_cfft_input = at(data, backward_cfft_input_);
            common::execute_cfft<true>(state_, common::AoSPtr<const F>{in}, forward_cfft_output, data);
            common::execute_rfft_convolve<F>({forward_cfft_output.real, forward_cfft_output.imag}, spectrum,
                                             {backward_cfft_input.real, backward_cfft_input.imag}, state_.cfft_order,
                                             rfft_w_.get());
            common::execute_cfft<false>(state_, backward_cfft_input, common::AoSPtr<F>{out}, data);
        }

        /**
         * fuse RFFT post-processing with the last pass or transpose when possible
         * @tparam OutPtr complex spectrum or F* for squared magnitudes
         * @param in real input samples
         * @param out spectrum or squared magnitudes from DC through Nyquist
         * @param scratch caller-provided workspace
         */
        template <typename OutPtr>
        void execute_forward(const F* in, OutPtr out, const std::span<F> scratch) const noexcept {
            F* data = check_scratch(scratch);
            if constexpr (common::TargetKernels::kPairedStockhamRFFT) {
                const bool paired = std::is_same_v<OutPtr, F*> ? paired_stockham_sqr_mag_ : paired_stockham_;
                if (paired && reuse_outputs_) {
                    common::execute_stockham_rfft(state_, in, out, data, rfft_w_.get());
                    return;
                }
            }
            if (state_.num_macro_stages != 0 && reuse_outputs_ && can_use_hybrid_forward_tail(in, out)) {
                common::execute_hybrid_macro<true>(state_, common::AoSPtr<const F>{in}, data);
                common::dispatch_hybrid_rfft_forward_tail(state_, out, data, at(data, forward_cfft_output_),
                                                          rfft_w_.get());
                return;
            }
            const auto forward_cfft_output = at(data, forward_cfft_output_);
            common::execute_cfft<true>(state_, common::AoSPtr<const F>{in}, forward_cfft_output, data);
            common::execute_rfft_forward_post(forward_cfft_output, out, state_.cfft_order, rfft_w_.get());
        }

        /**
         * pack the spectrum and run the backward CFFT
         * @tparam InPtr interleaved or split spectrum view
         * @param in bins from DC through Nyquist
         * @param out real output samples
         * @param scratch caller-provided workspace
         */
        template <typename InPtr>
        void execute_backward(InPtr in, F* out, const std::span<F> scratch) const noexcept {
            F* data = check_scratch(scratch);
            if (state_.num_macro_stages != 0 && reuse_outputs_ && !backward_buffers_overlap(in, out)) {
                // reuse the real output as SoA scratch, ending each restricted view before changing layouts
                common::execute_rfft_backward_pre(in, common::make_soa<F>({out, out + state_.cfft_size}),
                                                  state_.cfft_order, rfft_w_.get());
                common::execute_hybrid_macro<false>(state_, common::make_soa<F>({out, out + state_.cfft_size}), data);
                common::dispatch_hybrid_tail<false>(state_, common::AoSPtr<F>{out}, data);
                return;
            }
            const auto backward_cfft_input = at(data, backward_cfft_input_);
            common::execute_rfft_backward_pre(in, backward_cfft_input, state_.cfft_order, rfft_w_.get());
            common::execute_cfft<false>(state_, backward_cfft_input, common::AoSPtr<F>{out}, data);
        }
    };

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

    private:
        RFFTPlan<F> plan_;
        hwy::AlignedFreeUniquePtr<F[]> scratch_;

    public:
#ifdef ZLDSP_EXPERIMENT_RUNTIME_OUTPUT_REUSE
        /**
         * select output reuse for throughput comparisons
         * @param enabled allow transforms to reuse output buffers for intermediate results
         */
        void set_experiment_output_reuse(const bool enabled) noexcept {
            plan_.set_experiment_output_reuse(enabled);
        }
#endif

        /**
         * prepare the RFFT plan and allocate its scratch
         * @param rfft_order base-2 logarithm of the real sample count (order >= 1)
         */
        explicit RFFT(const size_t rfft_order) :
            plan_(rfft_order), scratch_(common::allocate_aligned<F>(plan_.get_scratch_size())) {
        }

        /**
         * get the transform length
         * @return number of real samples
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
         * perform forward RFFT from real input to AoS output
         * @param in_buffer n real samples
         * @param out_buffer n / 2 + 1 complex bins
         */
        void forward(const F* in_buffer, Complex* out_buffer) noexcept {
            plan_.forward(in_buffer, out_buffer, get_scratch());
        }

        /**
         * perform forward RFFT from real input to SoA output
         * @param in_buffer n real samples
         * @param out_buffer real and imaginary planes of n / 2 + 1 bins each
         */
        void forward(const F* in_buffer, SoA out_buffer) noexcept {
            plan_.forward(in_buffer, out_buffer, get_scratch());
        }

        /**
         * perform backward RFFT from AoS input to real output
         * @param in_buffer n / 2 + 1 complex bins
         * @param out_buffer n real samples
         */
        void backward(const Complex* in_buffer, F* out_buffer) noexcept {
            plan_.backward(in_buffer, out_buffer, get_scratch());
        }

        /**
         * perform backward RFFT from SoA input to real output
         * @param in_buffer real and imaginary planes of n / 2 + 1 bins each
         * @param out_buffer n real samples
         */
        void backward(ConstSoA in_buffer, F* out_buffer) noexcept {
            plan_.backward(in_buffer, out_buffer, get_scratch());
        }

        /**
         * perform backward RFFT from mutable SoA input to real output
         * @param in_buffer real and imaginary planes of n / 2 + 1 bins each
         * @param out_buffer n real samples
         */
        void backward(std::same_as<SoA> auto in_buffer, F* out_buffer) noexcept {
            backward(ConstSoA{in_buffer[0], in_buffer[1]}, out_buffer);
        }

        /**
         * perform forward RFFT and write squared magnitudes
         * @param in_buffer n real samples
         * @param out_buffer n / 2 + 1 squared magnitudes
         */
        void forward_sqr_mag(const F* in_buffer, F* out_buffer) noexcept {
            plan_.forward_sqr_mag(in_buffer, out_buffer, get_scratch());
        }

        /**
         * apply circular convolution with an AoS spectrum
         * @param in_buffer n real samples
         * @param spectrum n / 2 + 1 complex gains
         * @param out_buffer n real samples scaled by n / 2
         */
        void convolve(const F* in_buffer, const Complex* spectrum, F* out_buffer) noexcept {
            plan_.convolve(in_buffer, spectrum, out_buffer, get_scratch());
        }

        /**
         * apply circular convolution with a SoA spectrum
         * @param in_buffer n real samples
         * @param spectrum real and imaginary planes of n / 2 + 1 gains each
         * @param out_buffer n real samples scaled by n / 2
         */
        void convolve(const F* in_buffer, ConstSoA spectrum, F* out_buffer) noexcept {
            plan_.convolve(in_buffer, spectrum, out_buffer, get_scratch());
        }

        /**
         * apply circular convolution with a real spectrum
         * @param in_buffer n real samples
         * @param spectrum n / 2 + 1 real gains
         * @param out_buffer n real samples scaled by n / 2
         */
        void convolve(const F* in_buffer, const F* spectrum, F* out_buffer) noexcept {
            plan_.convolve(in_buffer, spectrum, out_buffer, get_scratch());
        }

    private:
        [[nodiscard]] std::span<F> get_scratch() noexcept {
            return {scratch_.get(), plan_.get_scratch_size()};
        }
    };
}

HWY_AFTER_NAMESPACE();

#endif
