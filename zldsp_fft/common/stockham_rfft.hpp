#if defined(ZLDSP_FFT_COMMON_STOCKHAM_RFFT_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef ZLDSP_FFT_COMMON_STOCKHAM_RFFT_HPP_
#undef ZLDSP_FFT_COMMON_STOCKHAM_RFFT_HPP_
#else
#define ZLDSP_FFT_COMMON_STOCKHAM_RFFT_HPP_
#endif

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <hwy/highway.h>

#include "rfft.hpp"
#include "stockham.hpp"

HWY_BEFORE_NAMESPACE();

namespace zldsp::fft::HWY_NAMESPACE::common {
    namespace hn = hwy::HWY_NAMESPACE;

    // fixed kernels cover the last two Stockham orders for L1 sizes from 16 through 128 KiB
    template <typename F>
    inline constexpr size_t kFirstPairedStockhamOrder = std::is_same_v<F, float> ? 10 : 9;

    /**
     * select the paired pass within two orders of the hybrid threshold
     * @tparam F scalar type
     * @param order packed CFFT order
     * @param hybrid_order first hybrid CFFT order
     * @return true for supported orders immediately below the threshold
     */
    template <typename F>
    [[nodiscard]] inline constexpr bool use_paired_stockham_rfft(const size_t order,
                                                                 const size_t hybrid_order) noexcept {
        constexpr size_t first = kFirstPairedStockhamOrder<F>;
        return TargetKernels::kPairedStockhamRFFT && order >= first && order <= first + 4 && order < hybrid_order &&
            order + 2 >= hybrid_order;
    }

    /**
     * choose three distinct scratch positions modulo the radix-4 arm length
     * @tparam F scalar type
     * @param m packed CFFT length
     * @return distance between positions in scalar elements
     */
    template <typename F>
    [[nodiscard]] inline constexpr size_t paired_stockham_step(const size_t m) noexcept {
        return std::min<size_t>(m / 16, 1024 / sizeof(F));
    }

    /**
     * separate both SoA output planes from the input streams of the paired pass
     * @tparam F scalar type
     * @param scratch original workspace base
     * @param out disjoint output planes
     * @param m packed CFFT length
     * @param input_offset scalar offset of the penultimate pass output in scratch
     * @return shifted workspace base for all Stockham passes
     */
    template <typename F>
    HWY_INLINE F* paired_stockham_workspace(F* scratch, SoAPtr<F> out, const size_t m,
                                            const size_t input_offset) noexcept {
        const size_t step = paired_stockham_step<F>(m);
        const size_t period = m / 4 * sizeof(F);
        const auto near_input = [&](const F* plane, const F* input) {
            const auto delta = reinterpret_cast<std::uintptr_t>(plane) - reinterpret_cast<std::uintptr_t>(input);
            const size_t distance = delta & (period - 1);
            return std::min(distance, period - distance) < step * sizeof(F) / 2;
        };
        // each plane can exclude at most one of the three positions
        for (size_t i = 0; i < 2; ++i) {
            const F* input = scratch + input_offset;
            if (!near_input(out.real, input) && !near_input(out.imag, input)) {
                break;
            }
            scratch += step;
        }
        return scratch;
    }

    /**
     * run through the penultimate Stockham pass, shared by all forward RFFT outputs
     * @tparam order packed CFFT order
     * @tparam F scalar type
     * @param in real input packed as adjacent sample pairs
     * @param scratch two aligned Stockham buffers
     * @param w twiddles in Stockham pass order
     * @return split input and twiddles for the final radix-4 pass
     */
    template <size_t order, typename F>
    HWY_NOINLINE StockhamRFFTInput<F> execute_stockham_rfft_prefix(const F* in, F* scratch, const F* w) noexcept {
        StockhamRFFTInput<F> result;
        execute_stockham_cfft_fixed<order, true>(AoSPtr<const F>{in}, &result, scratch, w);
        return result;
    }

    /**
     * fuse two mirrored radix-4 butterflies with forward RFFT post-processing
     * @note for M = 4Q, packed bin jQ + k pairs with (3 - j)Q + (Q - k)
     * @tparam order packed CFFT order
     * @tparam F scalar type
     * @tparam OutPtr complex spectrum or F* for squared magnitudes
     * @param in four length-Q subtransforms in two planes of M scalars, plus the final twiddles
     * @param out spectrum or squared magnitudes from DC through Nyquist
     * @param w ordinary RFFT weights followed by the paired weights
     */
    template <size_t order, typename F, typename OutPtr>
    HWY_NOINLINE void radix4_last_pass_rfft(StockhamRFFTInput<F> in, OutPtr out, const F* HWY_RESTRICT w) noexcept {
        static constexpr hn::ScalableTag<F> d;
        static constexpr size_t lanes = hn::MaxLanes(d);
        constexpr size_t m = size_t{1} << order;
        constexpr size_t q = m / 4;
        static_assert(q % (2 * lanes) == 0);
        const F* HWY_RESTRICT real = in.data;
        const F* HWY_RESTRICT imag = real + m;

        // unit twiddles at k = 0 give DC, Nyquist and the three other multiples of Q
        {
            F r[] = {real[0], real[q], real[2 * q], real[3 * q]};
            F i[] = {imag[0], imag[q], imag[2 * q], imag[3 * q]};
            const SoAPtr<F> bins{r, i};
            execute_cfft_order_2<true, F>(bins, bins);
            store_rfft_forward_endpoints(out, m, r[0], i[0]);

            // use the same arithmetic for the Q, 3Q pair and the shared center at 2Q
            const hn::CappedTag<F, 1> ds;
            const auto store_pairs = [&](auto dst, const size_t stride) HWY_ATTR {
                HWY_UNROLL(2)
                for (size_t j = 1; j <= 2; ++j) {
                    const size_t offset = rfft_weight_offset(j * q, lanes);
                    store_rfft_forward_pair(ds, dst, j * stride, (4 - j) * stride, hn::Set(ds, r[j]), hn::Set(ds, i[j]),
                                            hn::Set(ds, r[4 - j]), hn::Set(ds, i[4 - j]), hn::Set(ds, w[offset]),
                                            hn::Set(ds, w[offset + lanes]));
                }
            };
            if constexpr (std::is_same_v<OutPtr, F*>) {
                store_pairs(out, q);
            } else {
                // keep the one-lane pairs split to avoid an interleaved temporary on NEON
                store_pairs(bins, 1);
                common::store_scalar<true>(out.advance_complex(q), r[1], i[1]);
                common::store_scalar<true>(out.advance_complex(2 * q), r[2], i[2]);
                common::store_scalar<true>(out.advance_complex(3 * q), r[3], i[3]);
            }
        }

        struct Bin {
            hn::Vec<decltype(d)> r, i;
        };
        const F* HWY_RESTRICT packed = w + m;
        HWY_UNROLL(1)
        for (size_t k = 1; k <= q / 2; k += lanes) {
            // reverse the shifted low block to match the aligned block at Q - k
            const size_t mirror = q - k - lanes + 1;
            const F* HWY_RESTRICT twiddle = in.w + 6 * mirror;
            const auto butterfly = [&]<bool high>() HWY_ATTR {
                const auto load = [&](const F* plane, const size_t arm) HWY_ATTR {
                    if constexpr (high) {
                        return hn::Load(d, plane + arm * q + mirror);
                    } else {
                        return TargetKernels::reverse_rfft_bins(d, hn::LoadU(d, plane + arm * q + k));
                    }
                };
                const auto multiply = [&](const size_t arm) HWY_ATTR {
                    const auto r = load(real, arm);
                    const auto i = load(imag, arm);
                    const auto wr = hn::Load(d, twiddle + (2 * arm - 2) * lanes);
                    const auto wi = hn::Load(d, twiddle + (2 * arm - 1) * lanes);
                    if constexpr (high) {
                        return Bin{hn::NegMulAdd(i, wi, hn::Mul(r, wr)), hn::MulAdd(i, wr, hn::Mul(r, wi))};
                    } else {
                        // use W^(ak) = (-i)^a conj(W^(a(Q-k))) to preserve the rounded CFFT products
                        const auto tr = hn::MulAdd(i, wi, hn::Mul(r, wr));
                        const auto ti = hn::NegMulAdd(i, wr, hn::Mul(r, wi));
                        if (arm == 1) {
                            return Bin{hn::Neg(ti), hn::Neg(tr)};
                        } else if (arm == 2) {
                            return Bin{hn::Neg(tr), ti};
                        }
                        return Bin{ti, tr};
                    }
                };

                const auto t1 = multiply(1);
                const auto t3 = multiply(3);
                const Bin s2{hn::Add(t1.r, t3.r), hn::Add(t1.i, t3.i)};
                const Bin s3{hn::Sub(t1.r, t3.r), hn::Sub(t1.i, t3.i)};
                const auto t2 = multiply(2);
                const auto r0 = load(real, 0);
                const auto i0 = load(imag, 0);
                const Bin s0{hn::Add(r0, t2.r), hn::Add(i0, t2.i)};
                const Bin s1{hn::Sub(r0, t2.r), hn::Sub(i0, t2.i)};
                return std::array{
                    Bin{hn::Add(s0.r, s2.r), hn::Add(s0.i, s2.i)}, Bin{hn::Add(s1.r, s3.i), hn::Sub(s1.i, s3.r)},
                    Bin{hn::Sub(s0.r, s2.r), hn::Sub(s0.i, s2.i)}, Bin{hn::Sub(s1.r, s3.i), hn::Add(s1.i, s3.r)}};
            };

            const auto low = butterfly.template operator()<false>();
            const auto high = butterfly.template operator()<true>();
            // both blocks contain Q / 2 and compute the same values for its bins
            HWY_UNROLL(4)
            for (size_t j = 0; j < 4; ++j) {
                // delay the last two weight loads to avoid spilling vectors for interleaved stores
                if constexpr (std::is_same_v<OutPtr, AoSPtr<F>>) {
                    if (j == 2) {
                        HWY_FENCE;
                    }
                }
                const F* weights = packed + 8 * (k - 1) + 2 * j * lanes;
                store_rfft_forward_pair(d, out, (3 - j) * q + mirror, j * q + k, high[3 - j].r, high[3 - j].i, low[j].r,
                                        low[j].i, hn::Load(d, weights), hn::Load(d, weights + lanes));
            }
        }
    }

    /**
     * run the paired Stockham forward RFFT
     * @tparam F scalar type
     * @tparam OutPtr complex spectrum or F* for squared magnitudes
     * @param state packed CFFT plan
     * @param in real input, consumed by the prefix before any output stores
     * @param out spectrum or squared magnitudes from DC through Nyquist
     * @param scratch two Stockham buffers plus space to adjust their placement
     * @param w ordinary and paired RFFT weights
     */
    template <typename F, typename OutPtr>
    HWY_INLINE void execute_stockham_rfft(const CFFTState<F>& state, const F* in, OutPtr out, F* scratch,
                                          const F* w) noexcept {
        if constexpr (std::is_same_v<OutPtr, SoAPtr<F>>) {
            // the penultimate pass writes buffer 1 for even pass counts
            const size_t offset = stockham_num_passes(state.cfft_order) % 2 == 0 ? 2 * state.micro_stride : 0;
            scratch = paired_stockham_workspace(scratch, out, state.cfft_size, offset);
        }
        const auto execute = [&]<size_t order>() HWY_ATTR {
            const auto prefix = execute_stockham_rfft_prefix<order>(in, scratch, state.micro_w.get());
            radix4_last_pass_rfft<order>(prefix, out, w);
        };
        constexpr size_t first = kFirstPairedStockhamOrder<F>;
        switch (state.cfft_order) {
        case first:
            return execute.template operator()<first>();
        case first + 1:
            return execute.template operator()<first + 1>();
        case first + 2:
            return execute.template operator()<first + 2>();
        case first + 3:
            return execute.template operator()<first + 3>();
        default:
            HWY_DASSERT(state.cfft_order == first + 4);
            return execute.template operator()<first + 4>();
        }
    }
}

HWY_AFTER_NAMESPACE();

#endif
