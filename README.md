# zldsp::fft (develop)

Development, benchmarking, and analysis repository for `zldsp::fft`. To use the library in a project, see [zldsp_fft](https://github.com/ZL-Audio/zldsp_fft).

## Usage

Requirements: `Clang` (`AppleClang 16+` or `LLVM/Clang 17+`), `CMake` (`3.25+`), and `Ninja`. On Windows, run from a Visual Studio developer shell.

```console
git clone https://github.com/ZL-Audio/zldsp_fft_develop
cd zldsp_fft_develop
git submodule update --init
```

Run all benchmarks via a single CLI (`1 <= n0 <= n1 <= 30`, FFT size `N = 2^order`):

```console
python3 benchmark/run.py <accuracy|throughput|compare> <cfft|rfft> <n0> <n1> [options]
```

### Common Options

- `--double`: Use `double` precision (default: `float`).
- `--avx2` / `--sse2`: Select x86 SIMD target (default: SSE4.2 on x86; ARM uses NEON).
- `--apis`: Test all `zldsp::fft` layouts and APIs (AoS/SoA, `forward_sqr_mag`, RFFT `convolve`).
- `--repeats <k>`: Repetitions for random accuracy signals (`3`), throughput timings (`3`), or paired comparisons (`6`).
- `--artifacts-dir <dir>`: Build/temp directory (default: `<repo>/build_fft`, or system temp directory for `compare`).
- `--json <file>`: Write structured results to JSON.

### Accuracy

Default library accuracy requires **Python 3.10+** and `python-flint` (`--apis` does not):

```console
python3 -m pip install --only-binary=:all: -r benchmark/requirements-accuracy.txt
python3 benchmark/run.py accuracy cfft 2 20
python3 benchmark/run.py accuracy rfft 2 20 --apis --double
python3 -m unittest discover -s benchmark -p test_flint_reference.py -v
```

- **Library accuracy (default)**: Streams exact `binary64` samples from `fftw3_estimate`, `kfr`, and `zldsp` to compare against arbitrary-precision FLINT/Arb DFTs (`192`/`384`/`768`-bit ball arithmetic with relative uncertainty `<= min(2^-80, threshold/1024)`), and checks normalized round trips (`1/N` for CFFT; `2/N` for `zldsp` RFFT since backward scales by `N/2`).
- **API consistency (`--apis`)**: Validates all `zldsp` AoS/SoA layouts, `forward_sqr_mag`, and `convolve` overloads against the AoS reference path and small direct DFTs.
- **Metrics**: Reports worst relative RMSE and max absolute error (conservative upper bounds including reference uncertainty in library mode) across deterministic and random signals; fails above `--threshold` (`2e-5` for `float`, `2e-12` for `double`).

### Throughput

```console
python3 benchmark/run.py throughput cfft 5 20
python3 benchmark/run.py throughput rfft 5 20 --libraries zldsp kfr pffft vdsp
python3 benchmark/run.py throughput rfft 5 20 --standard-libraries
python3 benchmark/run.py throughput cfft 5 20 --all-libraries --double
python3 benchmark/run.py throughput rfft 5 20 --apis
```

- **Targets** (default: `zldsp`): `--libraries <lib ...>`, `--standard-libraries` (`zldsp`, `kfr`, `pffft`, plus installed `vdsp`, `ipp`, `armpl`, `armpl_estimate`), `--all-libraries` (adds `fftw3`, `fftw3_estimate`), or `--apis` (all `zldsp` layouts, `forward_sqr_mag`, and fused vs. separate `convolve`).
- **Measurement**: Reuses plans and buffers to time only transforms (using native split/unordered formats for vDSP and PFFFT), runs all selected targets at each order before advancing, and frees buffers between orders.
- **Timing & builds**: Per-repetition duration scales exponentially from `--min-time0` (`0.5`s at `n0`) to `--min-time1` (`5`s at `n1`), or fixed via `--min-time <s>`. Use `--build-only` or `--skip-build` to decouple building from timing.
- **Metrics**: Reports nominal **MFLOPS** from median single-call times across `--repeats` runs (`5*N*log2(N)` for CFFT, `2.5*N*log2(N)` for RFFT).

### Comparing Git Revisions

```console
python3 benchmark/run.py compare cfft 5 20 --repeats 6
python3 benchmark/run.py compare rfft 5 20 --apis --current HEAD --previous HEAD^
```

Alternates `--current` (default `HEAD`) and `--previous` (default `HEAD^`) across `--repeats` paired runs, reporting median times, speedup ratios (`> 1` is faster), percentage changes, and MAD.

### Supported Backends

`zldsp`, `fftw3`, `fftw3_estimate`, `kfr`, `pffft`, `vdsp`, `ipp`, `armpl`, `armpl_estimate` (`fftw3` and `armpl` use `FFTW_MEASURE`; `*_estimate` use `FFTW_ESTIMATE`). Set `ARMPL_DIR` or `IPP_ROOT` for non-default installations.

## Use `zldsp::fft` in another project

`zldsp::fft` is a C++20 header-only library built on Google Highway (`hwy`), supporting fixed-width 128-bit and 256-bit SIMD targets:

- **Static Dispatch**: Compile for a single fixed SIMD target (`zldsp::fft::CFFT<F>`, `zldsp::fft::RFFT<F>`) with direct calls.
- **Caller-owned Dynamic Dispatch**: Compile multiple SIMD targets in a single translation unit via `<hwy/foreach_target.h>` and dispatch at plan creation. Recommended for **GCC and Clang** (`clang++` / `clang-cl`).
- **Separately Compiled Dispatch**: Compile each x86-64 SIMD backend (`SSE2`, `SSE4`, `AVX2`) as a separate object library with dedicated ISA flags and dispatch at plan creation. Recommended for **MSVC** (and supported on GCC/Clang).

> [!IMPORTANT]
> Twiddle initialization relies on scoped pragmas to preserve intermediate IEEE 754 rounding. On **Clang / AppleClang / `clang-cl`**, do not use plain `-ffp-contract=fast` (or `-ffast-math` / `/fp:fast` without override), which can fuse operations in the LLVM backend despite local pragmas; use `-ffp-contract=fast-honor-pragmas` (or `/clang:-ffp-contract=fast-honor-pragmas` on `clang-cl`) instead. See [`tools/twiddle/README.md`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/tools/twiddle/README.md#compiler-settings) for details.

### Static Dispatch

Include [`zldsp_fft_cfft.hpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/zldsp_fft/zldsp_fft_cfft.hpp) / [`zldsp_fft_rfft.hpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/zldsp_fft/zldsp_fft_rfft.hpp), define `HWY_COMPILE_ONLY_STATIC`, and select the target ISA with compiler flags:

```cmake
target_compile_definitions(my_static_target PRIVATE HWY_COMPILE_ONLY_STATIC)
```

| SIMD Target | GCC/Clang                         | MSVC             |
| ----------- | --------------------------------- | ---------------- |
| SSE2        | `-march=x86-64`                   | no flag required |
| SSE4        | `-march=x86-64-v2 -maes -mpclmul` | not supported    |
| AVX2        | `-march=x86-64-v3 -maes -mpclmul` | `/arch:AVX2`     |
| NEON        | `-march=armv8-a+simd`             | `/arch:armv8.0`  |

See [`static_dispatch_caller.cpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/examples/static_dispatch_caller.cpp) for complete examples.

### Caller-owned Dynamic Dispatch

Re-include [`zldsp_fft_cfft-inl.hpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/zldsp_fft/zldsp_fft_cfft-inl.hpp) and [`zldsp_fft_rfft-inl.hpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/zldsp_fft/zldsp_fft_rfft-inl.hpp) with `<hwy/foreach_target.h>` in a wrapper translation unit to instantiate `zldsp::fft::HWY_NAMESPACE::CFFT<F>` / `RFFT<F>` per target and dispatch plan creation with `HWY_DYNAMIC_DISPATCH`.

Because `zldsp::fft` only supports 128-bit and 256-bit fixed-width SIMD, you must define `HWY_DISABLED_TARGETS` to disable unsupported targets (such as AVX-512 or SVE) and compile for your oldest supported baseline (e.g., `-march=x86-64` for SSE2):

```cmake
target_compile_definitions(my_dynamic_target PRIVATE "HWY_DISABLED_TARGETS=~(HWY_SSE2|HWY_AVX2)")
```

See [`dynamic_dispatch_wrapper.hpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/examples/dynamic_dispatch_wrapper.hpp), [`dynamic_dispatch_wrapper.cpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/examples/dynamic_dispatch_wrapper.cpp), and [`dynamic_dispatch_caller.cpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/examples/dynamic_dispatch_caller.cpp).

> [!WARNING]
> MSVC may cause **severe performance degradation** when the dispatch target is AVX2 and the baseline is SSE2. Use **Separately Compiled Dispatch** for runtime dispatch with MSVC.

### Separately Compiled Dispatch

With Highway available as the `hwy` target, [`separate_dispatch.cmake`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/examples/separate_dispatch.cmake) compiles [`dynamic_dispatch_wrapper.cpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/examples/dynamic_dispatch_wrapper.cpp) once per x86-64 backend with `HWY_COMPILE_ONLY_STATIC` and matching ISA flags, then links them into `zldsp_fft_separate_dispatch`:

```cmake
set(ZLDSP_FFT_SEPARATE_TARGETS SSE2 SSE4 AVX2)
include(path/to/zldsp_fft_develop/examples/separate_dispatch.cmake)
target_link_libraries(my_separate_target PRIVATE zldsp_fft_separate_dispatch)
```

- **Backends**: Choose from `SSE2`, `SSE4`, and `AVX2` (`SSE4` is not supported by MSVC). Include `SSE2` for a baseline fallback; plan creation throws `std::runtime_error` if no compiled backend supports the CPU.
- **Build settings**: The helper sets ISA flags only on the per-backend object libraries; your application, `hwy`, and the dispatcher inherit your own baseline, optimization, PIC, and IPO settings.
- **Integration**: Link `zldsp_fft_separate_dispatch` instead of compiling [`dynamic_dispatch_wrapper.cpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/examples/dynamic_dispatch_wrapper.cpp) directly. See [`separate_dispatch_wrapper.cpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/examples/separate_dispatch_wrapper.cpp), [`dynamic_dispatch_wrapper.hpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/examples/dynamic_dispatch_wrapper.hpp), and [`dynamic_dispatch_caller.cpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/examples/dynamic_dispatch_caller.cpp).

### Shared Plans and Caller-provided Scratch

`CFFT` and `RFFT` own the buffers a transform writes to, so one instance transforms on one thread at a time. `CFFTPlan` and `RFFTPlan` hold only the read-only part (twiddles and stage tables): every method is `const`, and any number of threads can transform with one plan at once, each passing its own scratch.

```cpp
const zldsp::fft::RFFTPlan<float> plan(order);
// plan.get_scratch_size() elements, aligned to RFFTPlan<float>::kScratchAlignment bytes
std::span<float> scratch = ...;
plan.forward(input, output, scratch);
```

The scratch can live anywhere, including the stack. Its size depends on the SIMD target and on cache sizes read at run time, so always ask the plan for it. The plans take the same layouts as `CFFT` and `RFFT`, and produce bit-identical results. See [`static_dispatch_caller.cpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/examples/static_dispatch_caller.cpp) for examples of allocating aligned scratch and using both plans.

For either runtime dispatch mode, use `zldsp_fft_example::prepare_cfft_plan<F>(order)` or
`zldsp_fft_example::prepare_rfft_plan<F>(order)` from `dynamic_dispatch_wrapper.hpp`. Each factory
selects the SIMD backend when it creates the const plan. `get_scratch_size()` returns the number of
`F` elements and `get_scratch_alignment()` returns the required alignment in bytes. Pass an empty
span when the size is zero. Each concurrent transform needs its own scratch and writable buffers.
The allocation below uses `<memory>` and `<new>`.

```cpp
const auto plan = zldsp_fft_example::prepare_cfft_plan<float>(order);

// Allocate once per worker and reuse for sequential transforms.
const auto size = plan->get_scratch_size();
const auto alignment = std::align_val_t{plan->get_scratch_alignment()};
auto deleter = [alignment](float* buffer) {
    ::operator delete[](buffer, alignment);
};
std::unique_ptr<float[], decltype(deleter)> storage{nullptr, deleter};
if (size != 0) {
    storage.reset(static_cast<float*>(::operator new[](size * sizeof(float), alignment)));
}
plan->forward(input, output, {storage.get(), size});
```

See [`dynamic_dispatch_caller.cpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/examples/dynamic_dispatch_caller.cpp) for both runtime-dispatched plans and their scratch-owning counterparts.

## License

`zldsp_fft` is licensed under the Apache-2.0 license ([LICENSE.md](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/LICENSE.md)). External submodules retain their respective licenses:

- FFTW3: `fftw3_impl/fftw3` (GPL-2.0)
- KFR: `kfr_impl/kfr` (GPL-2.0)
- PFFFT: `pffft_impl/pffft` (BSD-like)
- Google Benchmark: `google/benchmark` (Apache-2.0)
- Google Highway: `google/highway` (Apache-2.0)
