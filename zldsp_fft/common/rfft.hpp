#if defined(ZLDSP_FFT_COMMON_RFFT_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef ZLDSP_FFT_COMMON_RFFT_HPP_
#undef ZLDSP_FFT_COMMON_RFFT_HPP_
#else
#define ZLDSP_FFT_COMMON_RFFT_HPP_
#endif

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <hwy/highway.h>

#include "init.hpp"
#include "structure.hpp"
#include "target.hpp"

HWY_BEFORE_NAMESPACE();

namespace zldsp::fft::HWY_NAMESPACE::common {
    namespace hn = hwy::HWY_NAMESPACE;

    /**
     * write DC and Nyquist from packed CFFT bin zero
     * @tparam OutPtr complex spectrum or F* for squared magnitudes
     * @tparam F scalar type
     * @param out destination for bins 0 and m
     * @param m packed CFFT length
     * @param r0 real part of packed bin zero
     * @param i0 imaginary part of packed bin zero
     */
    template <typename OutPtr, typename F>
    HWY_INLINE void store_rfft_forward_endpoints(OutPtr out, const size_t m, const F r0, const F i0) noexcept {
        const F dc = r0 + i0;
        const F nyquist = r0 - i0;
        if constexpr (std::is_same_v<OutPtr, F*>) {
            out[0] = dc * dc;
            out[m] = nyquist * nyquist;
        } else {
            common::store_scalar<true>(out, dc, F{0});
            common::store_scalar<true>(out.advance_complex(m), nyquist, F{0});
        }
    }

    /**
     * apply forward RFFT post-processing to one pair of mirrored SIMD blocks
     * @note lane j pairs bins k + j and M - k - j for packed CFFT length M and theta = pi * (k + j) / M
     * @tparam D vector tag type
     * @tparam OutPtr complex spectrum or F* for squared magnitudes
     * @tparam V vector type
     * @param d vector tag
     * @param out destination for both blocks in ascending bin order
     * @param k first low bin
     * @param mirror lowest bin in the mirrored block
     * @param r1 real parts in ascending bin order
     * @param i1 imaginary parts in ascending bin order
     * @param r2 real parts in descending bin order
     * @param i2 imaginary parts in descending bin order
     * @param wc cos(theta) / 2 for the low bins
     * @param ws (1 + sin(theta)) / 2 for the low bins
     */
    template <typename D, typename OutPtr, typename V>
    HWY_INLINE void ZLDSP_FFT_VECTORCALL store_rfft_forward_pair(D d, OutPtr out, const size_t k, const size_t mirror,
                                                                 const V r1, const V i1, const V r2, const V i2,
                                                                 const V wc, const V ws) noexcept {
        const auto si = hn::Add(i1, i2);
        const auto dr = hn::Sub(r1, r2);

        const auto xr_k = hn::NegMulAdd(dr, ws, hn::MulAdd(si, wc, r1));
        const auto xi_k = hn::NegMulAdd(dr, wc, hn::NegMulAdd(si, ws, i1));
        const auto xr_mirror = hn::MulAdd(dr, ws, hn::NegMulAdd(si, wc, r2));
        const auto xi_mirror = hn::NegMulAdd(dr, wc, hn::NegMulAdd(si, ws, i2));

        // restore ascending order on the high side, including the shared center bin
        if constexpr (std::is_same_v<OutPtr, hn::TFromD<D>*>) {
            const auto mag2_k = hn::MulAdd(xr_k, xr_k, hn::Mul(xi_k, xi_k));
            const auto mag2_mirror = hn::MulAdd(xr_mirror, xr_mirror, hn::Mul(xi_mirror, xi_mirror));
            hn::StoreU(mag2_k, d, out + k);
            hn::StoreU(TargetKernels::reverse_rfft_bins(d, mag2_mirror), d, out + mirror);
        } else {
            common::store_complex<true>(d, out.advance_complex(k), xr_k, xi_k);
            common::store_complex<true>(d, out.advance_complex(mirror), TargetKernels::reverse_rfft_bins(d, xr_mirror),
                                        TargetKernels::reverse_rfft_bins(d, xi_mirror));
        }
    }

    /**
     * unpack mirrored CFFT bins into an RFFT spectrum or squared magnitudes
     * @tparam D vector tag type
     * @tparam F scalar type
     * @tparam OutPtr complex spectrum or F* for squared magnitudes
     * @param d vector tag
     * @param in split output of the packed forward CFFT
     * @param out spectrum or squared magnitudes from DC through Nyquist
     * @param cfft_order order of the packed CFFT
     * @param w cosine and shifted sine weights in vector blocks
     */
    template <typename D, typename F, typename OutPtr>
    HWY_INLINE void execute_rfft_forward_post_internal(D d, SoAPtr<F> in, OutPtr out, const size_t cfft_order,
                                                       const F* HWY_RESTRICT w) noexcept {
        const size_t cfft_size = static_cast<size_t>(1) << cfft_order;
        static constexpr size_t lanes = hn::MaxLanes(d);

        store_rfft_forward_endpoints(out, cfft_size, in.real[0], in.imag[0]);

        const size_t num_elements = cfft_size >> 1;
        const size_t num_blocks = (num_elements + lanes - 1) / lanes;

        for (size_t b = 0; b < num_blocks; ++b) {
            const size_t k = b * lanes + 1;

            const auto r1 = hn::LoadU(d, in.real + k);
            const auto i1 = hn::LoadU(d, in.imag + k);

            const auto r2_raw = hn::LoadU(d, in.real + cfft_size - k - lanes + 1);
            const auto i2_raw = hn::LoadU(d, in.imag + cfft_size - k - lanes + 1);

            const auto r2 = TargetKernels::reverse_rfft_bins(d, r2_raw);
            const auto i2 = TargetKernels::reverse_rfft_bins(d, i2_raw);

            const auto wc = hn::Load(d, &w[b * lanes * 2]);
            const auto ws = hn::Load(d, &w[b * lanes * 2 + lanes]);

            store_rfft_forward_pair(d, out, k, cfft_size - k - lanes + 1, r1, i1, r2, i2, wc, ws);
        }
    }

    /**
     * dispatch forward post-processing at the weight table's vector width
     * @tparam F scalar type
     * @tparam OutPtr complex spectrum or F* for squared magnitudes
     * @param in split output of the packed forward CFFT
     * @param out spectrum or squared magnitudes from DC through Nyquist
     * @param cfft_order order of the packed CFFT
     * @param w cosine and shifted sine weights in vector blocks
     */
    template <typename F, typename OutPtr>
    HWY_INLINE void execute_rfft_forward_post(SoAPtr<F> in, OutPtr out, const size_t cfft_order,
                                              const F* HWY_RESTRICT w) noexcept {
        dispatch_rfft_tag<F>(cfft_order, [&](auto d) HWY_ATTR {
            execute_rfft_forward_post_internal(d, in, out, cfft_order, w);
        });
    }

    /**
     * expand the packed CFFT to an RFFT spectrum in place
     * @tparam D vector tag type
     * @tparam F scalar type
     * @tparam Ptr writable interleaved or split view
     * @param d vector tag
     * @param buffer packed CFFT plus one extra bin, with disjoint planes for split data
     * @param cfft_order order of the packed CFFT
     * @param w cosine and shifted sine weights in vector blocks
     */
    template <typename D, typename F, typename Ptr>
    HWY_INLINE void execute_rfft_forward_post_inplace_internal(D d, Ptr buffer, const size_t cfft_order,
                                                               const F* HWY_RESTRICT w) noexcept {
        const size_t cfft_size = static_cast<size_t>(1) << cfft_order;
        static constexpr size_t lanes = hn::MaxLanes(d);

        F r0, i0;
        common::load_scalar<true>(buffer, r0, i0);
        store_rfft_forward_endpoints(buffer, cfft_size, r0, i0);

        const size_t num_elements = cfft_size >> 1;
        const size_t num_blocks = (num_elements + lanes - 1) / lanes;

        for (size_t b = 0; b < num_blocks; ++b) {
            const size_t k = b * lanes + 1;
            const size_t mirror = cfft_size - k - lanes + 1;

            // load both mirrored blocks before storing either, including the shared center bin
            hn::Vec<D> r1, i1, r2_raw, i2_raw;
            common::load_complex<true>(d, buffer.advance_complex(k), r1, i1);
            common::load_complex<true>(d, buffer.advance_complex(mirror), r2_raw, i2_raw);
            const auto r2 = TargetKernels::reverse_rfft_bins(d, r2_raw);
            const auto i2 = TargetKernels::reverse_rfft_bins(d, i2_raw);

            const auto wc = hn::Load(d, &w[b * lanes * 2]);
            const auto ws = hn::Load(d, &w[b * lanes * 2 + lanes]);
            store_rfft_forward_pair(d, buffer, k, mirror, r1, i1, r2, i2, wc, ws);
        }
    }

    /**
     * dispatch in-place forward post-processing at the weight table's vector width
     * @tparam F scalar type
     * @tparam Ptr writable interleaved or split view
     * @param buffer packed CFFT plus one extra bin, with disjoint planes for split data
     * @param cfft_order order of the packed CFFT
     * @param w cosine and shifted sine weights in vector blocks
     */
    template <typename F, typename Ptr>
    HWY_INLINE void execute_rfft_forward_post_inplace(Ptr buffer, const size_t cfft_order,
                                                      const F* HWY_RESTRICT w) noexcept {
        dispatch_rfft_tag<F>(cfft_order, [&](auto d) HWY_ATTR {
            execute_rfft_forward_post_inplace_internal(d, buffer, cfft_order, w);
        });
    }

    // number of rows processed per band, excluding the extra boundary row
    inline constexpr size_t kRFFTBandRows = 32;

    /**
     * load two adjacent values per row and transpose them into two SIMD columns
     * @tparam F scalar type
     * @tparam Address row address callback type
     * @param address callable returning the first value's address for a given lane
     * @return one vector per column in the row order supplied by address
     */
    template <typename F, typename Address>
    [[nodiscard]] HWY_INLINE auto load_rfft_columns(const Address& address) noexcept {
        static constexpr hn::ScalableTag<F> d;
        static constexpr size_t lanes = hn::MaxLanes(d);
        static_assert(lanes == 2 || lanes == 4 || lanes == 8);

        const hn::CappedTag<F, 2> d2;
        const auto load = [&](const size_t lane) HWY_ATTR {
            return hn::LoadU(d2, address(lane));
        };
        if constexpr (lanes == 8) {
            // transpose rows 0..3 and 4..7 in parallel in the two AVX2 halves
            const hn::Half<decltype(d)> d4;
            const auto rows01 = hn::Combine(d4, load(1), load(0));
            const auto rows23 = hn::Combine(d4, load(3), load(2));
            const auto rows45 = hn::Combine(d4, load(5), load(4));
            const auto rows67 = hn::Combine(d4, load(7), load(6));
            const auto a = hn::Combine(d, rows45, rows01);
            const auto b = hn::Combine(d, rows67, rows23);
            const auto even = hn::InterleaveLower(d, a, b);
            const auto odd = hn::InterleaveUpper(d, a, b);
            return std::array{hn::InterleaveLower(d, even, odd), hn::InterleaveUpper(d, even, odd)};
        } else if constexpr (lanes == 2) {
            const auto a = load(0);
            const auto b = load(1);
            return std::array{hn::InterleaveLower(d, a, b), hn::InterleaveUpper(d, a, b)};
        } else if constexpr (sizeof(F) == 8) {
            // group even and odd rows separately so each 128-bit half interleaves adjacent rows
            const auto even = hn::Combine(d, load(2), load(0));
            const auto odd = hn::Combine(d, load(3), load(1));
            return std::array{hn::InterleaveLower(d, even, odd), hn::InterleaveUpper(d, even, odd)};
        } else {
            const auto lo = hn::Combine(d, load(1), load(0));
            const auto hi = hn::Combine(d, load(3), load(2));
            return std::array{hn::ConcatEven(d, hi, lo), hn::ConcatOdd(d, hi, lo)};
        }
    }

    /**
     * transpose mirrored rows directly into the RFFT output
     * @note bin c * P + s pairs with (C - 1 - c) * P + (P - s) for s from start + 1 through start + height
     * @tparam micro_order compile-time leaf order, or 0 to use runtime_columns
     * @tparam band_rows band height, or 0 to process all P rows in a single tile
     * @tparam F scalar type
     * @tparam OutPtr complex spectrum or F* for squared magnitudes
     * @param low padded rows supplying the low columns in increasing row order
     * @param high_rows padded rows supplying the high columns in decreasing row order
     * @param start global row offset of the low band
     * @param out spectrum or squared magnitudes from DC through Nyquist
     * @param runtime_columns number of bins C per leaf
     * @param rows total number of leaves P
     * @param w forward RFFT weights
     */
    template <size_t micro_order, size_t band_rows, typename F, typename OutPtr>
    HWY_INLINE void transpose_rfft_rows(SoAPtr<const F> low, SoAPtr<const F> high_rows, const size_t start, OutPtr out,
                                        const size_t runtime_columns, const size_t rows,
                                        const F* HWY_RESTRICT w) noexcept {
        static constexpr size_t padding = get_transpose_padding<F>();
        const size_t columns = micro_order == 0 ? runtime_columns : size_t{1} << micro_order;
        const size_t row_stride = columns + padding;
        HWY_DASSERT(columns == runtime_columns);

        // keep only the outer stride dynamic on NEON to limit prefetching by Apple Clang
        const size_t loop_stride = TargetKernels::kRuntimeTransposeStride ? runtime_columns + padding : row_stride;

        static constexpr hn::ScalableTag<F> d;
        static constexpr size_t lanes = hn::MaxLanes(d);
        constexpr bool single_tile = band_rows == 0;
        const size_t height = single_tile ? rows : band_rows;
        if constexpr (single_tile) {
            HWY_ASSUME(rows >= lanes && rows % lanes == 0);
        } else {
            static_assert(band_rows % lanes == 0);
            HWY_DASSERT(rows % band_rows == 0 && start % band_rows == 0);
        }
        HWY_ASSUME(columns >= 4 && columns % 4 == 0);

        const size_t m = rows * columns;
        if constexpr (single_tile) {
            store_rfft_forward_endpoints(out, m, low.real[0], low.imag[0]);
        }

        for (size_t col = 0; col < columns / 2; col += 2) {
            HWY_UNROLL(1)
            for (size_t row = 0; row < height; row += lanes) {
                const size_t row_offset = row * loop_stride;
                const size_t mirror_offset = (height - 1) * row_stride - row_offset;
                // wrap row P into the next column unless the band already includes the extra row
                const size_t last_offset = single_tile && row + lanes == rows ? 1 : row_offset + lanes * row_stride;
                const auto transpose = [&](const F* plane, const bool high) HWY_ATTR {
                    const auto address = [&](const size_t lane) HWY_ATTR {
                        if (high) {
                            // read high rows backwards to match each low bin with its mirror
                            return plane + (mirror_offset - lane * row_stride) + (columns - col - 2);
                        }
                        const size_t offset = lane == lanes - 1 ? last_offset : row_offset + (lane + 1) * row_stride;
                        return plane + offset + col;
                    };

                    return load_rfft_columns<F>(address);
                };

                const auto low_r = transpose(low.real, false);
                const auto low_i = transpose(low.imag, false);
                const auto high_r = transpose(high_rows.real, true);
                const auto high_i = transpose(high_rows.imag, true);
                HWY_UNROLL(2)
                for (size_t j = 0; j < 2; ++j) {
                    const size_t index = (col + j) * rows + start + row;
                    const size_t k = index + 1;
                    // k - 1 is a multiple of lanes and each block stores wc followed by ws
                    const size_t w_offset = 2 * index;
                    const auto wc = hn::Load(d, w + w_offset);
                    const auto ws = hn::Load(d, w + w_offset + lanes);
                    // the two high columns mirror the low columns in reverse order
                    store_rfft_forward_pair(d, out, k, m - k - lanes + 1, low_r[j], low_i[j], high_r[1 - j],
                                            high_i[1 - j], wc, ws);
                }
            }
        }
    }

    /**
     * transpose a complete hybrid tile and use row zero for DC and Nyquist
     * @tparam micro_order compile-time leaf order, or 0 for runtime dispatch
     * @tparam F scalar type
     * @tparam OutPtr complex spectrum or F* for squared magnitudes
     * @param real first real row after padding
     * @param imag first imaginary row after padding
     * @param out spectrum or squared magnitudes from DC through Nyquist
     * @param runtime_columns number of bins per leaf
     * @param rows number of leaves in the tile
     * @param w forward RFFT weights
     */
    template <size_t micro_order, typename F, typename OutPtr>
    HWY_NOINLINE void transpose_rfft_single_tile(const F* HWY_RESTRICT real, const F* HWY_RESTRICT imag, OutPtr out,
                                                 const size_t runtime_columns, const size_t rows,
                                                 const F* HWY_RESTRICT w) noexcept {
        const SoAPtr<const F> tile{real, imag};
        transpose_rfft_rows<micro_order, 0>(tile, tile, 0, out, runtime_columns, rows, w);
    }

    /**
     * transpose one band of low bins and the matching high bins from the opposite band
     * @tparam micro_order compile-time leaf order, or 0 for runtime dispatch
     * @tparam F scalar type
     * @tparam OutPtr complex spectrum or F* for squared magnitudes
     * @param low band supplying local rows 1 through kRFFTBandRows
     * @param high band supplying local rows kRFFTBandRows - 1 through 0
     * @param start global row offset of the low band
     * @param out spectrum or squared magnitudes from DC through Nyquist
     * @param runtime_columns number of bins per leaf
     * @param rows total number of leaves across all bands
     * @param w forward RFFT weights
     */
    template <size_t micro_order, typename F, typename OutPtr>
    HWY_NOINLINE void transpose_rfft_band(SoAPtr<F> low, SoAPtr<F> high, const size_t start, OutPtr out,
                                          const size_t runtime_columns, const size_t rows,
                                          const F* HWY_RESTRICT w) noexcept {
        transpose_rfft_rows<micro_order, kRFFTBandRows>({low.real, low.imag}, {high.real, high.imag}, start, out,
                                                        runtime_columns, rows, w);
    }

    /**
     * reconstruct the packed CFFT input from mirrored RFFT bins
     * @tparam D vector tag type
     * @tparam F scalar type
     * @tparam InPtr interleaved or split spectrum view
     * @param d vector tag
     * @param in spectrum from DC through Nyquist
     * @param out split input for the packed backward CFFT
     * @param cfft_order order of the packed CFFT
     * @param w cosine and shifted sine weights in vector blocks
     */
    template <typename D, typename F, typename InPtr>
    HWY_INLINE void execute_rfft_backward_pre_internal(D d, InPtr in, SoAPtr<F> out, const size_t cfft_order,
                                                       const F* HWY_RESTRICT w) noexcept {
        const size_t cfft_size = static_cast<size_t>(1) << cfft_order;
        static constexpr size_t lanes = hn::MaxLanes(d);

        F r0, r_nyquist;
        [[maybe_unused]] F i0, i_nyquist;
        common::load_scalar<true>(in, r0, i0);
        common::load_scalar<true>(in.advance_complex(cfft_size), r_nyquist, i_nyquist);
        out.real[0] = (r0 + r_nyquist) * static_cast<F>(0.5);
        out.imag[0] = (r0 - r_nyquist) * static_cast<F>(0.5);

        const size_t num_elements = cfft_size >> 1;
        const size_t num_blocks = (num_elements + lanes - 1) / lanes;

        for (size_t b = 0; b < num_blocks; ++b) {
            const size_t k = b * lanes + 1;

            hn::Vec<decltype(d)> r1, i1;
            common::load_complex<true>(d, in.advance_complex(k), r1, i1);

            hn::Vec<decltype(d)> r2_raw, i2_raw;
            common::load_complex<true>(d, in.advance_complex(cfft_size - k - lanes + 1), r2_raw, i2_raw);

            const auto r2 = TargetKernels::reverse_rfft_bins(d, r2_raw);
            const auto i2 = TargetKernels::reverse_rfft_bins(d, i2_raw);

            const auto wc = hn::Load(d, &w[b * lanes * 2]);
            const auto ws = hn::Load(d, &w[b * lanes * 2 + lanes]);

            const auto si = hn::Add(i1, i2);
            const auto dr = hn::Sub(r1, r2);

            const auto zr_tmp = hn::NegMulAdd(si, wc, r1);
            const auto zr_k = hn::NegMulAdd(dr, ws, zr_tmp);
            const auto zi_tmp = hn::NegMulAdd(si, ws, i1);
            const auto zi_k = hn::MulAdd(dr, wc, zi_tmp);

            const auto zr_mirror_tmp = hn::MulAdd(si, wc, r2);
            const auto zr_mirror = hn::MulAdd(dr, ws, zr_mirror_tmp);
            const auto zi_mirror_tmp = hn::NegMulAdd(si, ws, i2);
            const auto zi_mirror = hn::MulAdd(dr, wc, zi_mirror_tmp);

            hn::StoreU(zr_k, d, out.real + k);
            hn::StoreU(zi_k, d, out.imag + k);

            const auto zr_mirror_reversed = TargetKernels::reverse_rfft_bins(d, zr_mirror);
            const auto zi_mirror_reversed = TargetKernels::reverse_rfft_bins(d, zi_mirror);

            hn::StoreU(zr_mirror_reversed, d, out.real + cfft_size - k - lanes + 1);
            hn::StoreU(zi_mirror_reversed, d, out.imag + cfft_size - k - lanes + 1);
        }
    }

    /**
     * dispatch backward pre-processing at the weight table's vector width
     * @tparam F scalar type
     * @tparam InPtr interleaved or split spectrum view
     * @param in spectrum from DC through Nyquist
     * @param out split input for the packed backward CFFT
     * @param cfft_order order of the packed CFFT
     * @param w cosine and shifted sine weights in vector blocks
     */
    template <typename F, typename InPtr>
    HWY_INLINE void execute_rfft_backward_pre(InPtr in, SoAPtr<F> out, const size_t cfft_order,
                                              const F* HWY_RESTRICT w) noexcept {
        dispatch_rfft_tag<F>(cfft_order, [&](auto d) HWY_ATTR {
            execute_rfft_backward_pre_internal(d, in, out, cfft_order, w);
        });
    }

    /**
     * multiply mirrored bins while converting between the two packed CFFTs
     * @tparam D vector tag type
     * @tparam F scalar type
     * @tparam SpectrumPtr interleaved, split or real spectrum view
     * @param d vector tag
     * @param in split output of the packed forward CFFT
     * @param spectrum filter gains from DC through Nyquist
     * @param out split input for the packed backward CFFT
     * @param cfft_order order of the packed CFFT
     * @param w cosine and shifted sine weights in vector blocks
     */
    template <typename D, typename F, typename SpectrumPtr>
    HWY_INLINE void execute_rfft_convolve_internal(D d, std::array<const F*, 2> in, SpectrumPtr spectrum,
                                                   std::array<F*, 2> out, const size_t cfft_order,
                                                   const F* HWY_RESTRICT w) noexcept {
        static constexpr bool real_spectrum = std::is_same_v<SpectrumPtr, const F*>;
        static constexpr size_t lanes = hn::MaxLanes(d);
        const size_t m = static_cast<size_t>(1) << cfft_order;

        const auto spectrum_real = [&](const size_t k) {
            if constexpr (real_spectrum) {
                return spectrum[k];
            } else {
                F re, im;
                common::load_scalar<true>(spectrum.advance_complex(k), re, im);
                return re;
            }
        };
        const F r0 = in[0][0], i0 = in[1][0];
        const F dc = (r0 + i0) * spectrum_real(0);
        const F nyquist = (r0 - i0) * spectrum_real(m);
        out[0][0] = (dc + nyquist) * F(0.5);
        out[1][0] = (dc - nyquist) * F(0.5);

        const size_t num_blocks = (m / 2 + lanes - 1) / lanes;
        for (size_t b = 0; b < num_blocks; ++b) {
            const size_t k = b * lanes + 1;
            const size_t mirror = m - k - lanes + 1;
            const auto r1 = hn::LoadU(d, in[0] + k);
            const auto i1 = hn::LoadU(d, in[1] + k);
            const auto r2 = TargetKernels::reverse_rfft_bins(d, hn::LoadU(d, in[0] + mirror));
            const auto i2 = TargetKernels::reverse_rfft_bins(d, hn::LoadU(d, in[1] + mirror));

            hn::Vec<D> h1r, h2r, h1i, h2i;
            if constexpr (real_spectrum) {
                h1r = hn::LoadU(d, spectrum + k);
                h2r = TargetKernels::reverse_rfft_bins(d, hn::LoadU(d, spectrum + mirror));
            } else {
                common::load_complex<true>(d, spectrum.advance_complex(k), h1r, h1i);
                common::load_complex<true>(d, spectrum.advance_complex(mirror), h2r, h2i);
                h2r = TargetKernels::reverse_rfft_bins(d, h2r);
                h2i = TargetKernels::reverse_rfft_bins(d, h2i);
            }

            const auto wc = hn::Load(d, w + b * lanes * 2);
            const auto ws = hn::Load(d, w + b * lanes * 2 + lanes);
            const auto dr = hn::Sub(h1r, h2r);
            const auto ar = hn::NegMulAdd(ws, dr, h1r);
            const auto br = hn::MulAdd(ws, dr, h2r);
            const auto cr = hn::Mul(wc, dr);

            auto o1r = hn::MulAdd(cr, i2, hn::Mul(ar, r1));
            auto o1i = hn::MulAdd(cr, r2, hn::Mul(ar, i1));
            auto o2r = hn::MulAdd(cr, i1, hn::Mul(br, r2));
            auto o2i = hn::MulAdd(cr, r1, hn::Mul(br, i2));
            if constexpr (!real_spectrum) {
                const auto di = hn::Add(h1i, h2i);
                const auto ai = hn::NegMulAdd(ws, di, h1i);
                const auto bi = hn::MulAdd(ws, di, hn::Neg(h2i));
                const auto ci = hn::Mul(wc, di);
                o1r = hn::NegMulAdd(ai, i1, hn::NegMulAdd(ci, r2, o1r));
                o1i = hn::MulAdd(ai, r1, hn::MulAdd(ci, i2, o1i));
                o2r = hn::MulAdd(bi, i2, hn::MulAdd(ci, r1, o2r));
                o2i = hn::NegMulAdd(bi, r2, hn::NegMulAdd(ci, i1, o2i));
            }

            hn::StoreU(o1r, d, out[0] + k);
            hn::StoreU(o1i, d, out[1] + k);
            hn::StoreU(TargetKernels::reverse_rfft_bins(d, o2r), d, out[0] + mirror);
            hn::StoreU(TargetKernels::reverse_rfft_bins(d, o2i), d, out[1] + mirror);
        }
    }

    /**
     * dispatch fused convolution at the weight table's vector width
     * @tparam F scalar type
     * @tparam SpectrumPtr interleaved, split or real spectrum view
     * @param in split output of the packed forward CFFT
     * @param spectrum filter gains from DC through Nyquist
     * @param out split input for the packed backward CFFT
     * @param cfft_order order of the packed CFFT
     * @param w cosine and shifted sine weights in vector blocks
     */
    template <typename F, typename SpectrumPtr>
    HWY_INLINE void execute_rfft_convolve(std::array<const F*, 2> in, SpectrumPtr spectrum, std::array<F*, 2> out,
                                          const size_t cfft_order, const F* HWY_RESTRICT w) noexcept {
        dispatch_rfft_tag<F>(cfft_order, [&](auto d) HWY_ATTR {
            execute_rfft_convolve_internal(d, in, spectrum, out, cfft_order, w);
        });
    }
}

HWY_AFTER_NAMESPACE();

#endif
