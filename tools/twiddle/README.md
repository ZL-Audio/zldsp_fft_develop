# Split Twiddle Generation

`zldsp::fft` generates CFFT and RFFT twiddle tables at plan initialization from a small static table of `DoubleDouble` (`{hi, lo}`) constants, with no runtime dependency on MPFR. Both `float` and `double` share compensated anchor construction; `double` retains compensated arithmetic through the final rotation and RFFT weights, while `float` combines anchor high words in `double` before narrowing.

## Generated Constants

[`generate.cpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/tools/twiddle/generate.cpp) emits [`twiddle_constants.hpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/zldsp_fft/common/twiddle_constants.hpp) in `zldsp::fft::detail::twiddle` (outside Highway's per-target namespaces so all precisions and SIMD targets share one copy per linked image):

- **`kAnchors[129]` (4,128 bytes)**: First-octant anchors $(\cos(2\pi j/1024),\; \sin(2\pi j/1024))$ for $0 \le j \le 128$, stored as `{hi, lo}` binary64 pairs.
- **Auxiliary constants (184 bytes)**:
  - `kTau`: Two-word $2\pi$.
  - `kInvSqrt2`: Directly rounded $\cos(\pi/4) = 1/\sqrt{2}$ (`1.0 / round(sqrt(2))` differs by 1 ULP in binary64).
  - `kSinResidual[5]` and `kCosResidual[5]`: Two-word Taylor coefficients for $\sin(t) - t$ (through degree 11) and $\cos(t) - 1$ (through degree 10) on $|t| < 2\pi/1024$.

Each constant is certified with outward-rounded MPFR bounds (`MPFR_RNDD` / `MPFR_RNDU`), doubling precision from 192 to 3,072 bits until both bounds round (`MPFR_RNDN`) to the same `hi` word and, after subtracting `hi`, the same residual `lo` word. Output uses hexadecimal float literals (`%a`) for host-independent reproduction.

## Algorithm and Rounding

Implemented in [`twiddle.hpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/zldsp_fft/common/twiddle.hpp) and [`init.hpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/zldsp_fft/common/init.hpp), assuming IEEE 754 binary32/binary64 round-to-nearest:

- **Embedded grid.** For power-of-two sizes $4 \le N \le 1024$, every requested first-octant root lies on the existing grid. Both precisions skip the split tables and read entry $k(1024/N)$. The double path keeps the full anchor for the real weights. The float path uses its high words.
- **Grouped roots.** For $N=2^t>1024$, `SplitTable` splits each first-octant index as $k=qB+r$ with $B=2^{\min(\lfloor(t-3)/2\rfloor,t-10)}$. At orders 11 through 17, the coarse anchors at $qB$ come directly from the embedded grid. Larger orders store both coarse and fine anchors in one vector. `SplitTable::generate` reuses the coarse anchor across a group of fine roots and stops at the requested index, even in a partial group.
- **Anchor construction.** `append_anchors` copies grid entries when available. For the remaining power-of-two indices, `seed` evaluates the degree-11 sine and degree-10 cosine polynomials in `DoubleDouble` below the first nonzero grid angle. Every other index $j$ combines two earlier rotations at `a = j & (j - 1)` and `j - a`. `product` uses a scalar Highway FMA when available and Dekker splitting ($2^{27}+1$) on SSE2/SSE4.
- **Rotation and rounding.** First-octant rotations carry the product residuals into the addition and normalize the resulting components. The sine terms have the same sign and the cosine difference is at least $1/\sqrt{2}$. Polynomial evaluation still normalizes each product. The final `double` rotation skips identity factors and uses the normalized high words for storage. The `float` path combines the high words in `double` before narrowing.
- **Precomputed tables.** Plans read aligned constants directly for the 16- and 32-point CFFT kernels and for Stockham leaves of 64, 128 and 256 points. Larger leaves copy the matching prefix (widths `4, 16, 64` or `8, 32`) into a contiguous buffer before generating the remaining passes. Ordinary RFFT weights through 64 real samples share a 62-scalar table. Storing the blocks largest first keeps every block aligned to its SIMD load width without padding. Larger and paired weight tables remain plan-owned.
- **Dense CFFT stages.** `generate_radix4` evaluates each first-octant root once and reflects it directly into the SIMD table. Stockham stores harmonics 1, 2 and 3, covering phases in $[0,3N/4)$. Macro DIF stores harmonics 1 and 2, covering $[0,N/2)$. For the third harmonic, exactly one of $k$, $k+N/4$, $k+N/2$ is divisible by three. The phase reflected about $3N/8$ swaps the real and imaginary components. Small stages repeat entries to fill SIMD lanes.
- **Signed radix-4 DIF.** The fourth arm uses digit $-1$ and multiplies by the conjugate of the first harmonic. Its child bin $j$ belongs to parent bin $4j-1$ modulo $N$. The plan carries the signed digit during digit reversal. For $P$ leaves, the final $(P-1)/3$ rows need a one-bin rotation, which the hybrid tail folds into the padded transpose tile.
- **Compact macro stages.** For 256-bit stages with `tile_width != 0`, `Stage<F>` caches first-octant roots through $\min(N/8,2(\text{tile\_width}-1))$ and folds fine indices with swaps and sign changes. `generate_dense_radix4_w<F, 1, 2>` stores two coarse roots per tile on the $N/\text{tile\_width}$ grid. Runtime reconstruction introduces its own rounding.
- **RFFT weights (`generate_rfft_pre_post_w`, `rfft_weights`)**: Emits $k$ and mirrored $N/4 - k$ weights directly into the SIMD-blocked layout (padded with `{0, 0.5}`).
  - `double`: Retains `a.s.lo` through $1 + \sin\theta$ before exact scaling by `0.5`.
  - `float`: Computes `0.5 * cos(theta)` and `0.5 * (1.0 + sin(theta))` in `double` before narrowing to `float` (accepting rare 1-ULP differences without midpoint checks).

## Compiler Settings

Compensated arithmetic (`two_sum`, `normalize`, and Dekker `product`) requires uncontracted intermediate rounding while preserving explicit Highway intrinsic FMAs. [`twiddle.hpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/zldsp_fft/common/twiddle.hpp) applies scoped pragmas and restores the surrounding settings afterward:

- **Clang / AppleClang**: Uses `float_control(precise, on, push)` and `clang fp contract(off)`. Supports default contraction (`-ffp-contract=on`), `-ffp-contract=off`, or `-ffp-contract=fast-honor-pragmas` (used by this repository's Release builds when supported, falling back to `-ffp-contract=on` on older Clang). **Do not use plain `-ffp-contract=fast`**, which can fuse operations in the backend despite IR pragmas.
- **GCC**: Uses scoped `GCC optimize("no-fast-math", "fp-contract=off")`.
- **MSVC** (Visual Studio 2022+): Uses scoped `float_control(precise, on, push)`, which disables implicit contraction while leaving intrinsic FMAs intact.

Unrestricted `-ffast-math` is outside the numerical contract.

## Regeneration and Verification

Offline tools require **MPFR 4.2+**, **GMP**, and **`pkg-config`**. From the repository root:

```sh
cmake -S . -B build_fft/twiddle-tools -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DTWIDDLE_ACCURACY_TEST=ON \
  -DBENCHMARK_SELF_TESTS=ON
cmake --build build_fft/twiddle-tools --parallel

# Verify the committed header matches generate.cpp.
build_fft/twiddle-tools/generate_twiddle_constants --check \
  zldsp_fft/common/twiddle_constants.hpp

# Regenerate after changing formulas or generator logic.
build_fft/twiddle-tools/generate_twiddle_constants \
  > zldsp_fft/common/twiddle_constants.hpp

# Run CTest (--quick audit + header check), then the full audit sweep.
ctest --test-dir build_fft/twiddle-tools --output-on-failure
build_fft/twiddle-tools/zldsp_fft_twiddle_accuracy
```

[`benchmark/twiddle_accuracy.cpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/benchmark/twiddle_accuracy.cpp) certifies reference values with outward-rounded MPFR intervals (doubling precision on ties) and checks:

- **Primitives**: `kInvSqrt2` and `product` high/residual words.
- **First-octant grids & RFFT weights**: Exhaustive through order 16 and at orders 20 and 22 (`2..12` with `--quick`), and sampled through order 30 (2,048 random indices plus neighbors of seed-anchor boundaries, coarse/fine split boundaries, axes, diagonals, the order-28 regression index $N/2 - 124{,}806{,}999$, and the order-30 float RFFT midpoint index $93{,}157{,}219$).
- **Folding and stored tables.** At orders 2 through 30 the audit compares grouped roots with indexed lookup, including partial final groups. It checks full-circle and partial-octant folding and verifies that both two- and three-harmonic generators write each requested root exactly once at orders `2..12`. It checks the stored micro and macro CFFT tables, capped-lane RFFT tables and layout sizes at orders `1..16` and `20`, or `1..14` and `16` with `--quick`.
- **Pass criteria**: `double` coefficients, embedded grids ($N \le 1024$), axes, and diagonals must match MPFR rounding (`0` ULPs; $\pm 0$ treated as equal). Other `float` coefficients ($N > 1024$) may differ by at most 1 ULP, reported as `float_rounding_differences` rather than `failures`.

Pass `-DUSE_AVX2=ON` or `-DUSE_SSE2=ON` on x86 to exercise those native paths. End-to-end transform and API accuracy remain covered by `python3 benchmark/run.py accuracy`.

## References

1. Martin Reinecke, **PocketFFT**, `sincos_2pibyn` in [`pocketfft_hdronly.h` (`4d865cba`)](https://github.com/mreineck/pocketfft/blob/4d865cba24359b05b37da4e75aee24498c3b78e7/pocketfft_hdronly.h#L345) — two-table angle-addition strategy.
2. Takeshi Ogita, Siegfried M. Rump, and Shin'ichi Oishi, **Accurate Sum and Dot Product**, *SIAM J. Sci. Comput.* 26(6), 1955–1988 (2005) — `TwoSum`, `FastTwoSum`, and `TwoProduct` (including FMA).
3. Laurent Fousse et al., **MPFR: A Multiple-Precision Binary Floating-Point Library with Correct Rounding**, *ACM Trans. Math. Softw.* 33(2), Article 13 (2007).

MPFR and GMP are offline tool/test dependencies and retain their own licenses; no third-party trigonometric code is included in the FFT headers.
