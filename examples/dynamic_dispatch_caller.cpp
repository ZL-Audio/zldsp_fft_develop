#include <array>
#include <complex>
#include <cstddef>
#include <iostream>
#include <memory>
#include <new>
#include <span>
#include <string>
#include <vector>

#include "dynamic_dispatch_wrapper.hpp"

template <typename F, typename FFT, typename... Scratch>
void run_cfft(FFT& cfft, const std::size_t order, Scratch... scratch) {
    const std::size_t fft_size = std::size_t{1} << order;
    using Complex = std::complex<F>;
    using SoA = std::array<F*, 2>;

    std::vector<Complex> complex_input(fft_size, Complex{F{1}, F{0}});
    std::vector<Complex> complex_output(fft_size);
    std::vector<F> complex_input_real(fft_size, F{1});
    std::vector<F> complex_input_imag(fft_size, F{0});
    std::vector<F> complex_output_real(fft_size);
    std::vector<F> complex_output_imag(fft_size);
    SoA complex_input_soa{complex_input_real.data(), complex_input_imag.data()};
    SoA complex_output_soa{complex_output_real.data(), complex_output_imag.data()};

    // CFFT forward AoS to AoS
    cfft.forward(complex_input.data(), complex_output.data(), scratch...);
    // CFFT forward AoS to SoA
    cfft.forward(complex_input.data(), complex_output_soa, scratch...);
    // CFFT forward SoA to AoS
    cfft.forward(complex_input_soa, complex_output.data(), scratch...);
    // CFFT forward SoA to SoA
    cfft.forward(complex_input_soa, complex_output_soa, scratch...);

    // CFFT backward AoS to AoS
    cfft.backward(complex_output.data(), complex_input.data(), scratch...);
    // CFFT backward AoS to SoA
    cfft.backward(complex_output.data(), complex_input_soa, scratch...);
    // CFFT backward SoA to AoS
    cfft.backward(complex_output_soa, complex_input.data(), scratch...);
    // CFFT backward SoA to SoA
    cfft.backward(complex_output_soa, complex_input_soa, scratch...);
}

template <typename F, typename FFT, typename... Scratch>
void run_rfft(FFT& rfft, const std::size_t order, Scratch... scratch) {
    const std::size_t fft_size = std::size_t{1} << order;
    using Complex = std::complex<F>;
    using SoA = std::array<F*, 2>;

    std::vector<F> real_input(fft_size, F{1});
    std::vector<Complex> real_output(fft_size / 2 + 1);
    std::vector<F> real_output_real(fft_size / 2 + 1);
    std::vector<F> real_output_imag(fft_size / 2 + 1);
    SoA real_output_soa{real_output_real.data(), real_output_imag.data()};

    // RFFT forward AoS
    rfft.forward(real_input.data(), real_output.data(), scratch...);
    // RFFT forward SoA
    rfft.forward(real_input.data(), real_output_soa, scratch...);

    // RFFT backward AoS
    rfft.backward(real_output.data(), real_input.data(), scratch...);
    // RFFT backward SoA
    rfft.backward(real_output_soa, real_input.data(), scratch...);
    // RFFT forward squared magnitude
    rfft.forward_sqr_mag(real_input.data(), real_output_real.data(), scratch...);

    const F scale = F(2) / static_cast<F>(fft_size);
    const std::vector<Complex> kernel_aos(fft_size / 2 + 1, Complex{scale, F(0)});
    const std::vector<F> kernel_real(fft_size / 2 + 1, scale);
    const std::vector<F> kernel_imag(fft_size / 2 + 1, F(0));
    const std::array<const F*, 2> kernel_soa{kernel_real.data(), kernel_imag.data()};
    std::vector<F> convolved(fft_size);
    // RFFT convolve AoS
    rfft.convolve(real_input.data(), kernel_aos.data(), convolved.data(), scratch...);
    // RFFT convolve SoA
    rfft.convolve(real_input.data(), kernel_soa, convolved.data(), scratch...);
    // RFFT convolve real
    rfft.convolve(real_input.data(), kernel_real.data(), convolved.data(), scratch...);
    // RFFT convolve in-place
    rfft.convolve(real_input.data(), kernel_real.data(), real_input.data(), scratch...);
}

template <typename F, typename Plan>
auto make_scratch(const Plan& plan) {
    const auto size = plan.get_scratch_size();
    const auto alignment = std::align_val_t{plan.get_scratch_alignment()};
    auto deleter = [alignment](F* buffer) {
        ::operator delete[](buffer, alignment);
    };
    F* buffer = nullptr;
    if (size != 0) {
        buffer = static_cast<F*>(::operator new[](size * sizeof(F), alignment));
    }
    return std::unique_ptr<F[], decltype(deleter)>(buffer, deleter);
}

template <typename F>
void run_plans(const std::size_t order) {
    const auto cfft = zldsp_fft_example::prepare_cfft_plan<F>(order);
    const auto rfft = zldsp_fft_example::prepare_rfft_plan<F>(order);

    // Each worker allocates its own scratch and can reuse it across sequential transforms.
    auto cfft_scratch = make_scratch<F>(*cfft);
    auto rfft_scratch = make_scratch<F>(*rfft);
    run_cfft<F>(*cfft, order, std::span<F>{cfft_scratch.get(), cfft->get_scratch_size()});
    run_rfft<F>(*rfft, order, std::span<F>{rfft_scratch.get(), rfft->get_scratch_size()});
}

int main(const int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " <start-order> <end-order>" << std::endl;
        return 2;
    }

    try {
        const std::size_t start_order = std::stoul(argv[1]);
        const std::size_t end_order = std::stoul(argv[2]);
        // CFFT float
        for (std::size_t order = start_order; order <= end_order; ++order) {
            std::unique_ptr<zldsp_fft_example::CFFT<float>> cfft =
                zldsp_fft_example::prepare_cfft<float>(order);
            run_cfft<float>(*cfft, order);
        }
        // CFFT double
        for (std::size_t order = start_order; order <= end_order; ++order) {
            std::unique_ptr<zldsp_fft_example::CFFT<double>> cfft =
                zldsp_fft_example::prepare_cfft<double>(order);
            run_cfft<double>(*cfft, order);
        }
        // RFFT float
        for (std::size_t order = start_order; order <= end_order; ++order) {
            std::unique_ptr<zldsp_fft_example::RFFT<float>> rfft =
                zldsp_fft_example::prepare_rfft<float>(order);
            run_rfft<float>(*rfft, order);
        }
        // RFFT double
        for (std::size_t order = start_order; order <= end_order; ++order) {
            std::unique_ptr<zldsp_fft_example::RFFT<double>> rfft =
                zldsp_fft_example::prepare_rfft<double>(order);
            run_rfft<double>(*rfft, order);
        }
        for (std::size_t order = start_order; order <= end_order; ++order) {
            run_plans<float>(order);
            run_plans<double>(order);
        }
    }
    catch (...) {
        std::cerr << "Invalid order range: " << argv[1] << " " << argv[2] << std::endl;
        return 2;
    }
    return 0;
}
