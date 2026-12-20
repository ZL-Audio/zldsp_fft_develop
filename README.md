# zldsp::fft (develop)

Development, benchmarking, and analysis repository for `zldsp::fft`. To use the library in a project, see [zldsp_fft](https://github.com/ZL-Audio/zldsp_fft).

## Benchmarking and Accuracy

Requirements: `Clang` (`AppleClang 16+` or `LLVM/Clang 17+`), `CMake` (`3.25+`), and `Ninja`. On Windows, run from a Visual Studio developer shell.

```console
git clone https://github.com/ZL-Audio/zldsp_fft_develop
cd zldsp_fft_develop
git submodule update --init
```

Run all benchmarks via a single CLI (`1 <= n0 <= n1 <= 30`, FFT size `N = 2^order`):

```console
python3 benchmark/run.py <accuracy|throughput|fftw-measure|compare> <cfft|rfft> <n0> <n1> [options]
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

- **Targets** default to `zldsp`. Use `--standard-libraries` for `zldsp`, `kfr`, `pffft` and available `ipp` and `armpl` backends. `--all-libraries` adds `fftw3`. Both presets include `vdsp` only on Apple silicon and omit estimate variants. On Intel Macs, select vDSP with `--libraries vdsp`. You can also request `fftw3_estimate` or `armpl_estimate` explicitly with `--libraries`.
- **API benchmarks** use `--apis` for all `zldsp` layouts, `forward_sqr_mag` and fused vs. separate `convolve`.
- **Measurement** reuses plans and buffers to time only transforms, runs all selected targets at each order before advancing, and frees buffers between orders.
- **Spectrum formats** follow each benchmark wrapper. PFFFT RFFT times the ordered API in both directions for float and double, with DC and Nyquist packed in the first pair. PFFFT CFFT uses unordered spectra. vDSP uses split buffers.
- **Timing & builds**: Per-repetition duration scales exponentially from `--min-time0` (`0.5`s at `n0`) to `--min-time1` (`5`s at `n1`), or fixed via `--min-time <s>`. Use `--build-only` or `--skip-build` to decouple building from timing.
- **Metrics**: Reports nominal **MFLOPS** from median single-call times across `--repeats` runs (`5*N*log2(N)` for CFFT, `2.5*N*log2(N)` for RFFT).

#### Reusing FFTW plans

`throughput` automatically saves [FFTW wisdom](https://www.fftw.org/fftw3_doc/Words-of-Wisdom_002dSaving-Plans.html) for `fftw3`, including in `--all-libraries` runs. The first run searches for plans outside the timed loop. Later processes reconstruct both directions from disk. The `fftw3_estimate` and ArmPL benchmarks, accuracy checks and commit comparisons never read this cache.

To move the search to a separate step, run `fftw-measure` on the benchmark CPU. For example, these commands prepare and then benchmark single-precision AVX2 RFFTs.

```console
python3 benchmark/run.py fftw-measure rfft 5 25 --avx2
python3 benchmark/run.py throughput rfft 5 25 --avx2 --libraries fftw3 --skip-build --fftw-wisdom only
```

Add `--double` to both commands for double precision. On Arm, omit `--avx2`. If the throughput binary is already built, `fftw-measure` also accepts `--skip-build` and the matching `--artifacts-dir`. A planning run saves each completed order, so you can resume an interrupted run with the same command.

- `--fftw-wisdom auto` (default) checks both directions with `FFTW_WISDOM_ONLY` and measures missing or incompatible plans. `only` fails on a miss. `off` plans from scratch without reading or writing cache files. Scripts can set `BENCH_FFTW_WISDOM` to the same values.
- `--fftw-wisdom-dir DIR` or `BENCH_FFTW_WISDOM_DIR` overrides `<repo>/build_fft/fftw-wisdom`. This directory stays separate from per-job `--artifacts-dir` paths. Files are separated by platform, CPU model (or hostname), transform, precision, ISA and order. FFTW checks compatibility across rebuilds. Use a fresh cache directory to retune after a compiler or planner change.
- On Apple silicon the build enables `mach_absolute_time`. On native Linux AArch64 it tests whether FFTW can read an advancing `CNTVCT_EL0` counter. If the fast timer is unavailable, the build uses [FFTW's slower timer](https://www.fftw.org/fftw3_doc/Cycle-Counters.html). Rebuild older Arm binaries before using `--skip-build`. They could silently estimate costs during `FFTW_MEASURE`.

On PACE, run `fftw-measure` inside a compute allocation for each CPU model, or let `throughput` populate the cache automatically. Both commands read the CPU model within the process's Linux affinity mask and print the selected directory. Jobs on different nodes with the same CPU model can reuse compatible plans even when each job builds from scratch. For example, two AVX2 jobs on different CPU models use separate paths.

```text
build_fft/fftw-wisdom/Linux-x86_64-Intel_R_Xeon_R_6972P/rfft-float-avx2/25.wisdom
build_fft/fftw-wisdom/Linux-x86_64-AMD_EPYC_9534_64-Core_Processor/rfft-float-avx2/25.wisdom
```

### Comparing Git Revisions

```console
python3 benchmark/run.py compare cfft 5 20 --repeats 6
python3 benchmark/run.py compare rfft 5 20 --apis --current HEAD --previous HEAD^
```

Alternates `--current` (default `HEAD`) and `--previous` (default `HEAD^`) across `--repeats` paired runs, reporting median times, speedup ratios (`> 1` is faster), percentage changes, and MAD.

### Supported Backends

`zldsp`, `fftw3`, `fftw3_estimate`, `kfr`, `pffft`, `vdsp`, `ipp`, `armpl`, `armpl_estimate` (`fftw3` and `armpl` use `FFTW_MEASURE`; `*_estimate` use `FFTW_ESTIMATE`). Set `ARMPL_DIR` or `IPP_ROOT` for non-default installations.

## Using `zldsp::fft` in Another Project

`zldsp::fft` is a C++20 header-only library built on Google Highway (`hwy`), supporting fixed-width 128-bit and 256-bit SIMD targets on **Clang** (`clang++`, `AppleClang`, `clang-cl`), **GCC**, and **MSVC**. It offers two orthogonal choices:

- **Scratch ownership**:
  - `CFFT<F>` / `RFFT<F>`: Own their scratch buffer; one instance transforms on one thread at a time.
  - `CFFTPlan<F>` / `RFFTPlan<F>`: Read-only plans with `const` transform methods and caller-provided scratch; shareable across threads with the same layouts and bit-identical results.
- **SIMD dispatch**:
  - **Static dispatch**: Compile for a single fixed SIMD target with direct calls.
  - **Dynamic dispatch**: Compile multiple SIMD targets in one wrapper translation unit via `<hwy/foreach_target.h>` and select the backend at plan creation (recommended for **GCC** and **Clang**).

> [!IMPORTANT]
> Twiddle initialization relies on scoped pragmas to preserve intermediate IEEE 754 rounding. On **Clang**, do not use plain `-ffp-contract=fast` (or `-ffast-math` / `/fp:fast` without override), which can fuse operations in the LLVM backend despite local pragmas; use `-ffp-contract=fast-honor-pragmas` (or `/clang:-ffp-contract=fast-honor-pragmas` on `clang-cl`) instead. See [`tools/twiddle/README.md`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/tools/twiddle/README.md#compiler-settings) for details.

### Static Dispatch

Include [`zldsp_fft_cfft.hpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/zldsp_fft/zldsp_fft_cfft.hpp) / [`zldsp_fft_rfft.hpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/zldsp_fft/zldsp_fft_rfft.hpp), define `HWY_COMPILE_ONLY_STATIC`, and select the target ISA with compiler flags:

```cmake
target_compile_definitions(my_static_target PRIVATE HWY_COMPILE_ONLY_STATIC)
```

| SIMD Target | GCC / Clang                       | MSVC             |
| ----------- | --------------------------------- | ---------------- |
| SSE2        | `-march=x86-64`                   | no flag required |
| SSE4        | `-march=x86-64-v2 -maes -mpclmul` | not supported    |
| AVX2        | `-march=x86-64-v3 -maes -mpclmul` | `/arch:AVX2`     |
| NEON        | `-march=armv8-a+simd`             | `/arch:armv8.0`  |

```cpp
#include <hwy/aligned_allocator.h>
#include "zldsp_fft_rfft.hpp"

// Scratch-owning single-thread API
zldsp::fft::RFFT<float> rfft(order);
rfft.forward(input, output);

// Shared read-only plan with caller-provided scratch
const zldsp::fft::RFFTPlan<float> plan(order);
hwy::AlignedVector<float> scratch(plan.get_scratch_size());
plan.forward(input, output, scratch);
```

See [`static_dispatch_caller.cpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/examples/static_dispatch_caller.cpp) for complete examples of `CFFT`, `RFFT`, `CFFTPlan`, and `RFFTPlan`.

### Dynamic Dispatch

Re-include [`zldsp_fft_cfft-inl.hpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/zldsp_fft/zldsp_fft_cfft-inl.hpp) and [`zldsp_fft_rfft-inl.hpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/zldsp_fft/zldsp_fft_rfft-inl.hpp) with `<hwy/foreach_target.h>` in a wrapper translation unit to instantiate `zldsp::fft::HWY_NAMESPACE::CFFT<F>` / `RFFT<F>` (and/or `CFFTPlan<F>` / `RFFTPlan<F>`) per target, then select the target at creation via `HWY_DYNAMIC_DISPATCH`.

Because `zldsp::fft` only supports 128-bit and 256-bit fixed-width SIMD, define `HWY_DISABLED_TARGETS` to disable unsupported targets (such as AVX-512 or SVE) and compile for your oldest supported baseline (e.g., `-march=x86-64` for SSE2):

```cmake
target_compile_definitions(my_dynamic_target PRIVATE "HWY_DISABLED_TARGETS=~(HWY_SSE2|HWY_AVX2)")
```

```cpp
#include <hwy/aligned_allocator.h>
#include "dynamic_dispatch_wrapper.hpp"

// Scratch-owning single-thread API
auto cfft = zldsp_fft_example::prepare_cfft<float>(order);
cfft->forward(input, output);

// Shared read-only plan with caller-provided scratch
const auto plan = zldsp_fft_example::prepare_cfft_plan<float>(order);
hwy::AlignedVector<float> scratch(plan->get_scratch_size());
plan->forward(input, output, scratch);
```

See [`dynamic_dispatch_wrapper.hpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/examples/dynamic_dispatch_wrapper.hpp), [`dynamic_dispatch_wrapper.cpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/examples/dynamic_dispatch_wrapper.cpp), and [`dynamic_dispatch_caller.cpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/examples/dynamic_dispatch_caller.cpp) for complete wrappers covering both scratch-owning transforms and shared plans.

> [!IMPORTANT]
> MSVC **may** cause **severe performance degradation** when the dispatch target is AVX2 and the baseline is SSE2. Benchmark throughput before using MSVC dynamic dispatch, or use `clang-cl` instead.

### Shared Plans and Scratch Requirements

`CFFTPlan` and `RFFTPlan` share twiddle and stage tables safely across concurrent `const` calls as long as each transform uses its own scratch and writable output buffers:

- **Size**: `get_scratch_size()` returns the minimum number of `F` elements and can depend on the SIMD target and runtime cache sizes. Pass an empty span when `get_scratch_size()` is `0`.
- **Alignment**: `hwy::AlignedVector<F>` satisfies alignment automatically. For custom or stack storage, align the buffer to `Plan::kScratchAlignment` bytes (or `plan->get_scratch_alignment()` in the dynamic interface) whenever the scratch size is nonzero.
- **Disjointness**: The entire scratch span must be disjoint from input, output, and any convolution spectrum (separate slices of one allocation are valid). In-place transforms may share input and output under the same scratch rule.
- **Per-worker slab**: Align the slab base to `alignment` bytes and pad each worker's byte stride to `((bytes + alignment - 1) / alignment) * alignment`, where `bytes = get_scratch_size() * sizeof(F)`. Each worker passes a span of `get_scratch_size()` elements at its offset.
- **Debug checks**: Debug builds validate scratch size and alignment via assertions.

## License

`zldsp_fft` is licensed under the Apache-2.0 license ([LICENSE.md](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/LICENSE.md)). External submodules retain their respective licenses:

- FFTW3: `fftw3_impl/fftw3` (GPL-2.0)
- KFR: `kfr_impl/kfr` (GPL-2.0)
- PFFFT: `pffft_impl/pffft` (BSD-like)
- Google Benchmark: `google/benchmark` (Apache-2.0)
- Google Highway: `google/highway` (Apache-2.0)
