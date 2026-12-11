#pragma once

#include <array>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <type_traits>

namespace zldsp_fft_example {
    template <typename F>
    using Complex = std::complex<F>;

    template <typename F>
    using SoA = std::array<F*, 2>;

    template <typename F>
    using ConstSoA = std::array<const F*, 2>;

    template <typename F>
    class CFFT {
    public:
        virtual ~CFFT() = default;

        [[nodiscard]] virtual int64_t target() const noexcept = 0;

        virtual void forward(const Complex<F>* input, Complex<F>* output) noexcept = 0;
        virtual void forward(const Complex<F>* input, SoA<F> output) noexcept = 0;
        virtual void forward(ConstSoA<F> input, Complex<F>* output) noexcept = 0;
        virtual void forward(ConstSoA<F> input, SoA<F> output) noexcept = 0;
        virtual void backward(const Complex<F>* input, Complex<F>* output) noexcept = 0;
        virtual void backward(const Complex<F>* input, SoA<F> output) noexcept = 0;
        virtual void backward(ConstSoA<F> input, Complex<F>* output) noexcept = 0;
        virtual void backward(ConstSoA<F> input, SoA<F> output) noexcept = 0;

        // For {re, im}, the compiler cannot deduce the auto parameter and selects the ConstSoA overload.
        void forward(std::same_as<SoA<F>> auto input, Complex<F>* output) noexcept {
            forward(ConstSoA<F>{input[0], input[1]}, output);
        }

        void forward(std::same_as<SoA<F>> auto input, SoA<F> output) noexcept {
            forward(ConstSoA<F>{input[0], input[1]}, output);
        }

        void backward(std::same_as<SoA<F>> auto input, Complex<F>* output) noexcept {
            backward(ConstSoA<F>{input[0], input[1]}, output);
        }

        void backward(std::same_as<SoA<F>> auto input, SoA<F> output) noexcept {
            backward(ConstSoA<F>{input[0], input[1]}, output);
        }
    };

    template <typename F>
    class RFFT {
    public:
        virtual ~RFFT() = default;

        [[nodiscard]] virtual int64_t target() const noexcept = 0;

        virtual void forward(const F* input, Complex<F>* output) noexcept = 0;
        virtual void forward(const F* input, SoA<F> output) noexcept = 0;
        virtual void backward(const Complex<F>* input, F* output) noexcept = 0;
        virtual void backward(ConstSoA<F> input, F* output) noexcept = 0;
        virtual void forward_sqr_mag(const F* input, F* output) noexcept = 0;
        virtual void convolve(const F* input, const Complex<F>* spectrum, F* output) noexcept = 0;
        virtual void convolve(const F* input, ConstSoA<F> spectrum, F* output) noexcept = 0;
        virtual void convolve(const F* input, const F* spectrum, F* output) noexcept = 0;

        // For {re, im}, the compiler cannot deduce the auto parameter and selects the ConstSoA overload.
        void backward(std::same_as<SoA<F>> auto input, F* output) noexcept {
            backward(ConstSoA<F>{input[0], input[1]}, output);
        }
    };

    // When get_scratch_size() is nonzero, pass at least that many elements aligned to
    // get_scratch_alignment() bytes. Scratch must be disjoint from input and output,
    // including for in-place transforms. An empty span is valid when the size is zero.
    // Each concurrent transform needs its own scratch and writable buffers.
    template <typename F>
    class CFFTPlan {
    public:
        virtual ~CFFTPlan() = default;

        [[nodiscard]] virtual int64_t target() const noexcept = 0;
        [[nodiscard]] virtual std::size_t get_scratch_size() const noexcept = 0;
        [[nodiscard]] virtual std::size_t get_scratch_alignment() const noexcept = 0;

        virtual void forward(const Complex<F>* input, Complex<F>* output, std::span<F> scratch) const noexcept = 0;
        virtual void forward(const Complex<F>* input, SoA<F> output, std::span<F> scratch) const noexcept = 0;
        virtual void forward(ConstSoA<F> input, Complex<F>* output, std::span<F> scratch) const noexcept = 0;
        virtual void forward(ConstSoA<F> input, SoA<F> output, std::span<F> scratch) const noexcept = 0;
        virtual void backward(const Complex<F>* input, Complex<F>* output, std::span<F> scratch) const noexcept = 0;
        virtual void backward(const Complex<F>* input, SoA<F> output, std::span<F> scratch) const noexcept = 0;
        virtual void backward(ConstSoA<F> input, Complex<F>* output, std::span<F> scratch) const noexcept = 0;
        virtual void backward(ConstSoA<F> input, SoA<F> output, std::span<F> scratch) const noexcept = 0;

        // For {re, im}, the compiler cannot deduce the auto parameter and selects the ConstSoA overload.
        void forward(std::same_as<SoA<F>> auto input, Complex<F>* output, std::span<F> scratch) const noexcept {
            forward(ConstSoA<F>{input[0], input[1]}, output, scratch);
        }

        void forward(std::same_as<SoA<F>> auto input, SoA<F> output, std::span<F> scratch) const noexcept {
            forward(ConstSoA<F>{input[0], input[1]}, output, scratch);
        }

        void backward(std::same_as<SoA<F>> auto input, Complex<F>* output, std::span<F> scratch) const noexcept {
            backward(ConstSoA<F>{input[0], input[1]}, output, scratch);
        }

        void backward(std::same_as<SoA<F>> auto input, SoA<F> output, std::span<F> scratch) const noexcept {
            backward(ConstSoA<F>{input[0], input[1]}, output, scratch);
        }
    };

    // The same scratch and buffer requirements apply to real transforms.
    // Scratch must also be disjoint from the convolution spectrum.
    template <typename F>
    class RFFTPlan {
    public:
        virtual ~RFFTPlan() = default;

        [[nodiscard]] virtual int64_t target() const noexcept = 0;
        [[nodiscard]] virtual std::size_t get_scratch_size() const noexcept = 0;
        [[nodiscard]] virtual std::size_t get_scratch_alignment() const noexcept = 0;

        virtual void forward(const F* input, Complex<F>* output, std::span<F> scratch) const noexcept = 0;
        virtual void forward(const F* input, SoA<F> output, std::span<F> scratch) const noexcept = 0;
        virtual void backward(const Complex<F>* input, F* output, std::span<F> scratch) const noexcept = 0;
        virtual void backward(ConstSoA<F> input, F* output, std::span<F> scratch) const noexcept = 0;
        virtual void forward_sqr_mag(const F* input, F* output, std::span<F> scratch) const noexcept = 0;
        virtual void convolve(const F* input, const Complex<F>* spectrum, F* output,
                              std::span<F> scratch) const noexcept = 0;
        virtual void convolve(const F* input, ConstSoA<F> spectrum, F* output,
                              std::span<F> scratch) const noexcept = 0;
        virtual void convolve(const F* input, const F* spectrum, F* output, std::span<F> scratch) const noexcept = 0;

        // For {re, im}, the compiler cannot deduce the auto parameter and selects the ConstSoA overload.
        void backward(std::same_as<SoA<F>> auto input, F* output, std::span<F> scratch) const noexcept {
            backward(ConstSoA<F>{input[0], input[1]}, output, scratch);
        }
    };

    namespace detail {
        std::unique_ptr<CFFT<float>> prepare_cfft_float(std::size_t order);
        std::unique_ptr<CFFT<double>> prepare_cfft_double(std::size_t order);
        std::unique_ptr<RFFT<float>> prepare_rfft_float(std::size_t order);
        std::unique_ptr<RFFT<double>> prepare_rfft_double(std::size_t order);
        std::unique_ptr<const CFFTPlan<float>> prepare_cfft_plan_float(std::size_t order);
        std::unique_ptr<const CFFTPlan<double>> prepare_cfft_plan_double(std::size_t order);
        std::unique_ptr<const RFFTPlan<float>> prepare_rfft_plan_float(std::size_t order);
        std::unique_ptr<const RFFTPlan<double>> prepare_rfft_plan_double(std::size_t order);
    }

    template <typename F>
    std::unique_ptr<CFFT<F>> prepare_cfft(const std::size_t order) {
        if constexpr (std::is_same_v<F, float>) {
            return detail::prepare_cfft_float(order);
        }
        else if constexpr (std::is_same_v<F, double>) {
            return detail::prepare_cfft_double(order);
        }
        else {
            static_assert(std::is_same_v<F, float> || std::is_same_v<F, double>);
        }
    }

    template <typename F>
    std::unique_ptr<RFFT<F>> prepare_rfft(const std::size_t order) {
        if constexpr (std::is_same_v<F, float>) {
            return detail::prepare_rfft_float(order);
        }
        else if constexpr (std::is_same_v<F, double>) {
            return detail::prepare_rfft_double(order);
        }
        else {
            static_assert(std::is_same_v<F, float> || std::is_same_v<F, double>);
        }
    }

    template <typename F>
    std::unique_ptr<const CFFTPlan<F>> prepare_cfft_plan(const std::size_t order) {
        if constexpr (std::is_same_v<F, float>) {
            return detail::prepare_cfft_plan_float(order);
        }
        else if constexpr (std::is_same_v<F, double>) {
            return detail::prepare_cfft_plan_double(order);
        }
        else {
            static_assert(std::is_same_v<F, float> || std::is_same_v<F, double>);
        }
    }

    template <typename F>
    std::unique_ptr<const RFFTPlan<F>> prepare_rfft_plan(const std::size_t order) {
        if constexpr (std::is_same_v<F, float>) {
            return detail::prepare_rfft_plan_float(order);
        }
        else if constexpr (std::is_same_v<F, double>) {
            return detail::prepare_rfft_plan_double(order);
        }
        else {
            static_assert(std::is_same_v<F, float> || std::is_same_v<F, double>);
        }
    }
}
