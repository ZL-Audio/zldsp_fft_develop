#include "dynamic_dispatch_wrapper.hpp"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "dynamic_dispatch_wrapper.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

#include "zldsp_fft_cfft-inl.hpp"
#include "zldsp_fft_rfft-inl.hpp"

HWY_BEFORE_NAMESPACE();

namespace zldsp_fft_example::HWY_NAMESPACE {
    template <typename F>
    class CFFTImpl final : public CFFT<F> {
    public:
        explicit CFFTImpl(const std::size_t order) :
            cfft_(order) {
        }

        int64_t target() const noexcept override {
            return HWY_TARGET;
        }

        void forward(const Complex<F>* input, Complex<F>* output) noexcept override {
            cfft_.forward(input, output);
        }

        void forward(const Complex<F>* input, SoA<F> output) noexcept override {
            cfft_.forward(input, output);
        }

        void forward(std::array<const F*, 2> input, Complex<F>* output) noexcept override {
            cfft_.forward(input, output);
        }

        void forward(std::array<const F*, 2> input, SoA<F> output) noexcept override {
            cfft_.forward(input, output);
        }

        void backward(const Complex<F>* input, Complex<F>* output) noexcept override {
            cfft_.backward(input, output);
        }

        void backward(const Complex<F>* input, SoA<F> output) noexcept override {
            cfft_.backward(input, output);
        }

        void backward(std::array<const F*, 2> input, Complex<F>* output) noexcept override {
            cfft_.backward(input, output);
        }

        void backward(std::array<const F*, 2> input, SoA<F> output) noexcept override {
            cfft_.backward(input, output);
        }

    private:
        zldsp::fft::HWY_NAMESPACE::CFFT<F> cfft_;
    };

    template <typename F>
    class RFFTImpl final : public RFFT<F> {
    public:
        explicit RFFTImpl(const std::size_t order) :
            rfft_(order) {
        }

        int64_t target() const noexcept override {
            return HWY_TARGET;
        }

        void forward(const F* input, Complex<F>* output) noexcept override {
            rfft_.forward(input, output);
        }

        void forward(const F* input, SoA<F> output) noexcept override {
            rfft_.forward(input, output);
        }

        void backward(const Complex<F>* input, F* output) noexcept override {
            rfft_.backward(input, output);
        }

        void backward(std::array<const F*, 2> input, F* output) noexcept override {
            rfft_.backward(input, output);
        }

        void forward_sqr_mag(const F* input, F* output) noexcept override {
            rfft_.forward_sqr_mag(input, output);
        }

        void convolve(const F* input, const Complex<F>* spectrum, F* output) noexcept override {
            rfft_.convolve(input, spectrum, output);
        }

        void convolve(const F* input, std::array<const F*, 2> spectrum, F* output) noexcept override {
            rfft_.convolve(input, spectrum, output);
        }

        void convolve(const F* input, const F* spectrum, F* output) noexcept override {
            rfft_.convolve(input, spectrum, output);
        }

    private:
        zldsp::fft::HWY_NAMESPACE::RFFT<F> rfft_;
    };

    template <typename F>
    class CFFTPlanImpl final : public CFFTPlan<F> {
        using Plan = zldsp::fft::HWY_NAMESPACE::CFFTPlan<F>;

    public:
        explicit CFFTPlanImpl(const std::size_t order) : plan_(order) {
        }

        int64_t target() const noexcept override {
            return HWY_TARGET;
        }

        std::size_t get_scratch_size() const noexcept override {
            return plan_.get_scratch_size();
        }

        std::size_t get_scratch_alignment() const noexcept override {
            return Plan::kScratchAlignment;
        }

        void forward(const Complex<F>* input, Complex<F>* output, std::span<F> scratch) const noexcept override {
            plan_.forward(input, output, scratch);
        }

        void forward(const Complex<F>* input, SoA<F> output, std::span<F> scratch) const noexcept override {
            plan_.forward(input, output, scratch);
        }

        void forward(std::array<const F*, 2> input, Complex<F>* output, std::span<F> scratch) const noexcept override {
            plan_.forward(input, output, scratch);
        }

        void forward(std::array<const F*, 2> input, SoA<F> output, std::span<F> scratch) const noexcept override {
            plan_.forward(input, output, scratch);
        }

        void backward(const Complex<F>* input, Complex<F>* output, std::span<F> scratch) const noexcept override {
            plan_.backward(input, output, scratch);
        }

        void backward(const Complex<F>* input, SoA<F> output, std::span<F> scratch) const noexcept override {
            plan_.backward(input, output, scratch);
        }

        void backward(std::array<const F*, 2> input, Complex<F>* output, std::span<F> scratch) const noexcept override {
            plan_.backward(input, output, scratch);
        }

        void backward(std::array<const F*, 2> input, SoA<F> output, std::span<F> scratch) const noexcept override {
            plan_.backward(input, output, scratch);
        }

    private:
        const Plan plan_;
    };

    template <typename F>
    class RFFTPlanImpl final : public RFFTPlan<F> {
        using Plan = zldsp::fft::HWY_NAMESPACE::RFFTPlan<F>;

    public:
        explicit RFFTPlanImpl(const std::size_t order) : plan_(order) {
        }

        int64_t target() const noexcept override {
            return HWY_TARGET;
        }

        std::size_t get_scratch_size() const noexcept override {
            return plan_.get_scratch_size();
        }

        std::size_t get_scratch_alignment() const noexcept override {
            return Plan::kScratchAlignment;
        }

        void forward(const F* input, Complex<F>* output, std::span<F> scratch) const noexcept override {
            plan_.forward(input, output, scratch);
        }

        void forward(const F* input, SoA<F> output, std::span<F> scratch) const noexcept override {
            plan_.forward(input, output, scratch);
        }

        void backward(const Complex<F>* input, F* output, std::span<F> scratch) const noexcept override {
            plan_.backward(input, output, scratch);
        }

        void backward(std::array<const F*, 2> input, F* output, std::span<F> scratch) const noexcept override {
            plan_.backward(input, output, scratch);
        }

        void forward_sqr_mag(const F* input, F* output, std::span<F> scratch) const noexcept override {
            plan_.forward_sqr_mag(input, output, scratch);
        }

        void convolve(const F* input, const Complex<F>* spectrum, F* output,
                      std::span<F> scratch) const noexcept override {
            plan_.convolve(input, spectrum, output, scratch);
        }

        void convolve(const F* input, std::array<const F*, 2> spectrum, F* output,
                      std::span<F> scratch) const noexcept override {
            plan_.convolve(input, spectrum, output, scratch);
        }

        void convolve(const F* input, const F* spectrum, F* output, std::span<F> scratch) const noexcept override {
            plan_.convolve(input, spectrum, output, scratch);
        }

    private:
        const Plan plan_;
    };

    CFFT<float>* prepare_cfft_float_impl(const std::size_t order) {
        return new CFFTImpl<float>(order);
    }

    CFFT<double>* prepare_cfft_double_impl(const std::size_t order) {
        return new CFFTImpl<double>(order);
    }

    RFFT<float>* prepare_rfft_float_impl(const std::size_t order) {
        return new RFFTImpl<float>(order);
    }

    RFFT<double>* prepare_rfft_double_impl(const std::size_t order) {
        return new RFFTImpl<double>(order);
    }

    const CFFTPlan<float>* prepare_cfft_plan_float_impl(const std::size_t order) {
        return new CFFTPlanImpl<float>(order);
    }

    const CFFTPlan<double>* prepare_cfft_plan_double_impl(const std::size_t order) {
        return new CFFTPlanImpl<double>(order);
    }

    const RFFTPlan<float>* prepare_rfft_plan_float_impl(const std::size_t order) {
        return new RFFTPlanImpl<float>(order);
    }

    const RFFTPlan<double>* prepare_rfft_plan_double_impl(const std::size_t order) {
        return new RFFTPlanImpl<double>(order);
    }
}

HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace zldsp_fft_example {
    HWY_EXPORT(prepare_cfft_float_impl);
    HWY_EXPORT(prepare_cfft_double_impl);
    HWY_EXPORT(prepare_rfft_float_impl);
    HWY_EXPORT(prepare_rfft_double_impl);
    HWY_EXPORT(prepare_cfft_plan_float_impl);
    HWY_EXPORT(prepare_cfft_plan_double_impl);
    HWY_EXPORT(prepare_rfft_plan_float_impl);
    HWY_EXPORT(prepare_rfft_plan_double_impl);

    namespace detail {
        std::unique_ptr<CFFT<float>> prepare_cfft_float(const std::size_t order) {
            return std::unique_ptr<CFFT<float>>(
                HWY_DYNAMIC_DISPATCH(prepare_cfft_float_impl)(order));
        }

        std::unique_ptr<CFFT<double>> prepare_cfft_double(const std::size_t order) {
            return std::unique_ptr<CFFT<double>>(
                HWY_DYNAMIC_DISPATCH(prepare_cfft_double_impl)(order));
        }

        std::unique_ptr<RFFT<float>> prepare_rfft_float(const std::size_t order) {
            return std::unique_ptr<RFFT<float>>(
                HWY_DYNAMIC_DISPATCH(prepare_rfft_float_impl)(order));
        }

        std::unique_ptr<RFFT<double>> prepare_rfft_double(const std::size_t order) {
            return std::unique_ptr<RFFT<double>>(
                HWY_DYNAMIC_DISPATCH(prepare_rfft_double_impl)(order));
        }

        std::unique_ptr<const CFFTPlan<float>> prepare_cfft_plan_float(const std::size_t order) {
            return std::unique_ptr<const CFFTPlan<float>>(
                HWY_DYNAMIC_DISPATCH(prepare_cfft_plan_float_impl)(order));
        }

        std::unique_ptr<const CFFTPlan<double>> prepare_cfft_plan_double(const std::size_t order) {
            return std::unique_ptr<const CFFTPlan<double>>(
                HWY_DYNAMIC_DISPATCH(prepare_cfft_plan_double_impl)(order));
        }

        std::unique_ptr<const RFFTPlan<float>> prepare_rfft_plan_float(const std::size_t order) {
            return std::unique_ptr<const RFFTPlan<float>>(
                HWY_DYNAMIC_DISPATCH(prepare_rfft_plan_float_impl)(order));
        }

        std::unique_ptr<const RFFTPlan<double>> prepare_rfft_plan_double(const std::size_t order) {
            return std::unique_ptr<const RFFTPlan<double>>(
                HWY_DYNAMIC_DISPATCH(prepare_rfft_plan_double_impl)(order));
        }
    }
}

#endif
