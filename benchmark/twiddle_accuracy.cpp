// independent MPFR coefficient audit
#include "zldsp_fft_cfft.hpp"
#include "zldsp_fft_rfft.hpp"

#include <mpfr.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace fft = zldsp::fft::HWY_STATIC_NAMESPACE::common;
namespace tw = fft::twiddle;
namespace hn = hwy::HWY_STATIC_NAMESPACE;

namespace {
    struct Reference { double d; float f; };

    class Oracle {
    public:
        Oracle() { mpfr_inits2(192, x_, lower_, upper_, static_cast<mpfr_ptr>(nullptr)); }
        ~Oracle() { mpfr_clears(x_, lower_, upper_, static_cast<mpfr_ptr>(nullptr)); }

        Reference get(const size_t k, const size_t n, const bool sine,
                      const bool shifted = false, const bool forward = false) {
            for (mpfr_prec_t precision = 192; precision <= 3072; precision *= 2) {
                mpfr_set_prec(lower_, precision);
                mpfr_set_prec(upper_, precision);
                // indices below 2^30 are exact
                mpfr_set_d(x_, static_cast<double>(k), MPFR_RNDN);
                mpfr_mul_2si(x_, x_, 1 - static_cast<long>(std::countr_zero(n)), MPFR_RNDN);
                if (forward) {
                    mpfr_neg(x_, x_, MPFR_RNDN);
                }
                if (sine) {
                    mpfr_sinpi(lower_, x_, MPFR_RNDD);
                    mpfr_sinpi(upper_, x_, MPFR_RNDU);
                } else {
                    mpfr_cospi(lower_, x_, MPFR_RNDD);
                    mpfr_cospi(upper_, x_, MPFR_RNDU);
                }
                if (shifted) {
                    mpfr_add_ui(lower_, lower_, 1, MPFR_RNDD);
                    mpfr_add_ui(upper_, upper_, 1, MPFR_RNDU);
                    mpfr_div_2ui(lower_, lower_, 1, MPFR_RNDD);
                    mpfr_div_2ui(upper_, upper_, 1, MPFR_RNDU);
                }
                const Reference r{mpfr_get_d(lower_, MPFR_RNDN), mpfr_get_flt(lower_, MPFR_RNDN)};
                if (r.d == mpfr_get_d(upper_, MPFR_RNDN) && r.f == mpfr_get_flt(upper_, MPFR_RNDN)) {
                    return r;
                }
            }
            throw std::runtime_error("MPFR interval did not determine rounding");
        }

        void product(const double a, const double b, double& hi, double& lo) {
            mpfr_set_prec(lower_, 192);
            mpfr_set_d(x_, a, MPFR_RNDN);
            mpfr_mul_d(lower_, x_, b, MPFR_RNDN); // exact binary64 product at 192 bits
            hi = mpfr_get_d(lower_, MPFR_RNDN);
            mpfr_sub_d(lower_, lower_, hi, MPFR_RNDN);
            lo = mpfr_get_d(lower_, MPFR_RNDN);
        }

    private:
        mpfr_t x_, lower_, upper_;
    };

    struct Stats {
        std::uint64_t checked = 0, wrong = 0, zero_wrong = 0, max_steps = 0;
        std::uint64_t float_rounding_differences = 0;
        double max_abs = 0.0;

        template <typename F>
        void check(const F actual, const F expected, const char* label, const size_t n, const size_t k,
                   const bool allow_float_rounding = false) {
            ++checked;
            if (actual == expected) { // accept either zero sign
                return;
            }
            if (!std::isfinite(actual)) {
                throw std::runtime_error("Nonfinite coefficient");
            }
            using Bits = std::conditional_t<sizeof(F) == 4, std::uint32_t, std::uint64_t>;
            const auto ordered = [](const F value) -> std::uint64_t {
                constexpr Bits sign = Bits{1} << (8 * sizeof(F) - 1);
                const Bits bits = std::bit_cast<Bits>(value);
                return bits & sign ? sign - (bits & (sign - 1)) : sign + bits;
            };
            const auto a = ordered(actual), b = ordered(expected);
            const auto steps = a > b ? a - b : b - a;
            max_steps = std::max(max_steps, steps);
            max_abs = std::max(max_abs, std::abs(static_cast<double>(actual) - static_cast<double>(expected)));
            if constexpr (std::is_same_v<F, float>) {
                if (allow_float_rounding && expected != 0.0f && steps <= 1) {
                    ++float_rounding_differences;
                    return;
                }
            }
            ++wrong;
            if (expected == F{0}) {
                ++zero_wrong;
            }
            if (wrong <= 8) {
                std::cerr << label << ": N=" << n << " k=" << k << " bits=" << 8 * sizeof(F)
                          << " actual=" << std::hexfloat << actual << " expected=" << expected
                          << std::defaultfloat << '\n';
            }
        }

        template <typename F>
        void check(const F actual, const Reference r, const char* label, const size_t n, const size_t k,
                   const bool allow_float_rounding = false) {
            if constexpr (sizeof(F) == 4) {
                check(actual, r.f, label, n, k, allow_float_rounding);
            } else {
                check(actual, r.d, label, n, k, allow_float_rounding);
            }
        }

        template <typename F, typename Expected>
        void coefficient(const F actual, const Expected expected, const char* label,
                         const size_t n, const size_t k) {
            // keep embedded grids, axes, and diagonals exact
            const bool allow = std::is_same_v<F, float> && n > 1024 && (k & (n / 8 - 1)) != 0;
            check(actual, expected, label, n, k, allow);
        }
    };

    void primitives(Oracle& oracle, Stats& stats) {
        const auto diagonal = oracle.get(1, 8, false);
        stats.check(zldsp::fft::detail::twiddle::kInvSqrt2, diagonal, "diagonal", 8, 1);
        stats.check(static_cast<float>(zldsp::fft::detail::twiddle::kInvSqrt2), diagonal, "diagonal", 8, 1);
        for (const auto [a, b] : std::array<std::pair<double, double>, 4>{{
                 {0x1.0000000000001p+0, 0x1.fffffffffffffp-1}, {0x1.921fb54442d18p+2, 0x1.23456p-30},
                 {0x1.6a09e667f3bcdp-1, 0x1.6a09e667f3bcdp-1}, {0.0, 1.0}}}) {
            double hi, lo;
            oracle.product(a, b, hi, lo);
            const auto p = tw::product(a, b);
            stats.check(p.hi, hi, "product high", 0, 0);
            stats.check(p.lo, lo, "product residual", 0, 0);
        }
    }

    size_t split_width(const unsigned order) {
        return size_t{1} << (order > 10 ? std::min((order - 3) / 2, order - 10) : 0);
    }

    std::vector<size_t> sampled_indices(const unsigned order) {
        const size_t n = size_t{1} << order, last = n / 8;
        const size_t split = split_width(order);
        std::vector<size_t> indices{0, last};
        const auto neighbors = [&](const size_t k) {
            if (k > 0 && k <= last) indices.push_back(k - 1);
            if (k <= last) indices.push_back(k);
            if (k < last) indices.push_back(k + 1);
        };
        std::mt19937_64 random(0x51f17 + order);
        for (unsigned j = 0; j < 2048; ++j) {
            indices.push_back(random() % (last + 1));
        }
        for (size_t j = 0; j <= 128; ++j) {
            neighbors(last * j / 128); // seed boundaries
            neighbors(std::min(last, j * split));
            neighbors(last - std::min(last, j * split));
        }
        // order-28 split regression
        if (order == 28) neighbors(n / 2 - 124806999);
        // float RFFT rounding midpoint
        if (order == 30) neighbors(93157219);
        std::sort(indices.begin(), indices.end());
        indices.erase(std::unique(indices.begin(), indices.end()), indices.end());
        return indices;
    }

    template <typename F>
    void grouped_roots(const tw::SplitTable& table, const size_t n, const size_t last) {
        size_t next = 0;
        tw::SplitTable::generate<F>(n, last, [&](const size_t k, const auto root) {
            using Bytes = std::array<std::byte, sizeof(root)>;
            if (k != next || k > last || std::bit_cast<Bytes>(root) != std::bit_cast<Bytes>(table.octant<F>(k))) {
                throw std::runtime_error("Grouped root differs from indexed lookup");
            }
            ++next;
        });
        if (next != last + 1) throw std::runtime_error("Missing grouped roots");
    }

    void grid(const unsigned order, const bool exhaustive, Oracle& oracle, Stats& stats) {
        const size_t n = size_t{1} << order;
        const tw::SplitTable table(n, n / 8);
        // check partial final groups on sampled orders
        const size_t last = exhaustive ? n / 8 : 2 * split_width(order) + 1;
        grouped_roots<float>(table, n, last);
        grouped_roots<double>(table, n, last);
        const auto check = [&](const size_t k) {
            const auto a = table.octant<double>(k);
            const auto f = table.octant<float>(k);
            const auto c = oracle.get(k, n, false), s = oracle.get(k, n, true);
            const auto shifted_c = oracle.get(k, n, false, true), shifted_s = oracle.get(k, n, true, true);
            const auto cd = tw::rfft_weights(a);
            const auto cf = tw::rfft_weights(f);
            const auto md = tw::rfft_weights(tw::Anchor{a.s, a.c});
            const auto mf = tw::rfft_weights(tw::Pair<double>{f.s, f.c});
            stats.check(a.c.hi, c, "cos", n, k);
            stats.check(a.s.hi, s, "sin", n, k);
            stats.coefficient(static_cast<float>(f.c), c, "cos", n, k);
            stats.coefficient(static_cast<float>(f.s), s, "sin", n, k);
            stats.check(cd.c, c.d * 0.5, "cos/2", n, k);
            stats.coefficient(cf.c, c.f * 0.5f, "cos/2", n, k);
            stats.check(md.c, s.d * 0.5, "mirror cos/2", n, k);
            stats.coefficient(mf.c, s.f * 0.5f, "mirror cos/2", n, k);
            stats.check(cd.s, shifted_s, "(1+sin)/2", n, k);
            stats.coefficient(cf.s, shifted_s, "(1+sin)/2", n, k);
            stats.check(md.s, shifted_c, "mirror (1+sin)/2", n, k);
            stats.coefficient(mf.s, shifted_c, "mirror (1+sin)/2", n, k);
        };
        if (exhaustive) {
            for (size_t k = 0; k <= n / 8; ++k) check(k);
        } else {
            for (const auto k : sampled_indices(order)) check(k);
        }
        std::cout << "grid order " << order << (exhaustive ? " exhaustive" : " sampled") << '\n' << std::flush;
    }

    template <size_t harmonics, typename F>
    void dense_writes(const size_t n, const tw::Stage<F>& roots, Stats& stats) {
        const size_t width = n / 4;
        std::vector<unsigned char> written(harmonics * width);
        tw::generate_radix4<F, harmonics>(n, [&](const size_t m, const size_t k, const tw::Pair<F> p) {
            if (m >= harmonics || k >= width || written[m * width + k]++) {
                throw std::runtime_error("Invalid or duplicate dense twiddle write");
            }
            const auto expected = roots.forward(k * (m + 1));
            stats.check(p.c, expected.c, "dense cosine", n, k * (m + 1));
            stats.check(p.s, expected.s, "dense sine", n, k * (m + 1));
        });
        if (std::find(written.begin(), written.end(), 0) != written.end()) {
            throw std::runtime_error("Missing dense twiddle write");
        }
    }

    template <typename F>
    void folding(const unsigned order, Oracle& oracle, Stats& stats) {
        const size_t n = size_t{1} << order;
        const tw::Stage<F> roots(n, n / 8);
        for (size_t k = 0; k < n; ++k) {
            const auto p = roots.forward(k);
            stats.coefficient(p.c, oracle.get(k, n, false, false, true), "fold cosine", n, k);
            stats.coefficient(p.s, oracle.get(k, n, true, false, true), "fold sine", n, k);
        }
        // check that macro DIF and Stockham write each requested root exactly once
        dense_writes<2>(n, roots, stats);
        dense_writes<3>(n, roots, stats);
        // check partial-octant aliases
        const size_t last = std::min<size_t>(7, n / 8);
        const tw::Stage<F> prefix(n, last);
        for (size_t k = 0; k <= last; ++k) {
            for (const size_t quadrant : {size_t{0}, n / 4, n / 2, 3 * n / 4}) {
                for (const size_t j : {(quadrant + k) & (n - 1), (quadrant - k) & (n - 1)}) {
                    const auto p = prefix.forward(j);
                    stats.coefficient(p.c, oracle.get(j, n, false, false, true), "prefix cosine", n, j);
                    stats.coefficient(p.s, oracle.get(j, n, true, false, true), "prefix sine", n, j);
                }
            }
        }
    }

    template <typename F>
    void emitted(const unsigned order, Oracle& oracle, Stats& stats) {
        // constant evaluation rules out any system calls
        static_assert(fft::get_cfft_config<F>(9).micro_order == 9);
        const size_t n = size_t{1} << order;
        constexpr size_t lanes = hn::MaxLanes(hn::ScalableTag<F>());
        const auto state = fft::make_cfft_state<F>(order);
        if (order <= 9 && state.micro_order != order) throw std::runtime_error("Unexpected hybrid CFFT");
        const auto component = [&](const F value, const size_t k, const size_t denominator, const bool sine) {
            stats.coefficient(value, oracle.get(k, denominator, sine, false, true), "stored CFFT", denominator, k);
        };
        const auto dense = [&](const F* values, const size_t span, const size_t denominator,
                               const size_t pack, const size_t harmonics) {
            const size_t block_size = 2 * harmonics * pack;
            const size_t count = 2 * harmonics * std::max(span, pack);
            for (size_t off = 0; off < count; ++off) {
                const size_t block = off / block_size, sub = off % block_size;
                const size_t k = (block * pack + sub % pack) % (denominator / 4);
                const size_t harmonic = 1 + sub / (2 * pack);
                component(values[off], k * harmonic, denominator, (sub / pack) % 2 != 0);
            }
            return count;
        };
        size_t offset = 0;
        const size_t micro_size = size_t{1} << state.micro_order;
        const F* const micro_w = state.micro_w.get();
        if (state.micro_order >= 4 && (!micro_w || !hwy::IsAligned(micro_w, lanes * sizeof(F)))) {
            throw std::runtime_error("Missing or misaligned CFFT weights");
        }
        if (state.micro_order < 4) {
            if (micro_w) throw std::runtime_error("Unexpected small CFFT weights");
        } else if (state.micro_order < 6) {
            const F* const roots = micro_size == 16 ? fft::kShortCFFTRoots<F, 16>.data()
                                                     : fft::kShortCFFTRoots<F, 32>.data();
            if (micro_w != roots) throw std::runtime_error("Short CFFT weights are not shared");
            const size_t width = micro_size / 4;
            for (size_t m = 1; m <= 3; ++m) {
                for (size_t k = 0; k < width; ++k, ++offset) {
                    component(micro_w[offset], k * m, micro_size, false);
                    component(micro_w[3 * width + offset], k * m, micro_size, true);
                }
            }
        } else {
            // work backwards from the transform length, independently of the plan's order rules
            size_t first = micro_size;
            size_t passes = 1;
            while (first > 8) {
                first /= 4;
                ++passes;
            }
            if (first != fft::stockham_first_radix(state.micro_order) ||
                passes != fft::stockham_num_passes(state.micro_order)) {
                throw std::runtime_error("Stockham schedule mismatch");
            }
            const F* const prefix = first == 4 ? fft::kStockhamPrefix<F, 4>.data() : fft::kStockhamPrefix<F, 8>.data();
            if ((micro_w == prefix) != (micro_size / 4 <= fft::kStockhamPrefixMaxWidth)) {
                throw std::runtime_error("Unexpected Stockham table storage");
            }
            for (size_t width = first; width < micro_size; width *= 4) {
                const size_t pack = width == 4 ? std::max<size_t>(4, lanes) : lanes;
                const size_t count = dense(micro_w + offset, width, 4 * width, pack, 3);
                if (count != fft::stockham_w_stride<F>(width)) throw std::runtime_error("Micro layout mismatch");
                offset += count;
            }
        }
        offset = 0;
        for (size_t i = 0; i < state.macro_stages.size(); ++i) {
            const size_t sub_n = n >> (2 * i), width = sub_n / 4;
            const auto stage = state.macro_stages[i];
            const size_t fine = stage.tile_width == 0 ? width : stage.tile_width;
            size_t count = dense(state.macro_w.get() + offset, fine, sub_n, lanes, 2);
            if (stage.tile_width != 0) {
                const size_t coarse = width / fine;
                const size_t scalars = dense(state.macro_w.get() + offset + count, coarse, sub_n / fine, 1, 2);
                count += ((scalars + lanes - 1) / lanes) * lanes;
            }
            if (count != stage.w_stride) throw std::runtime_error("Macro layout mismatch");
            offset += count;
        }
        const auto config = fft::get_cfft_config<F>(order - 1);
        const bool paired = fft::use_paired_stockham_rfft<F>(order - 1, config.hybrid_order);
        if (order <= 10 && (config.micro_order != order - 1 || config.hybrid_order != 0 || paired)) {
            throw std::runtime_error("Unexpected cache-dependent RFFT plan");
        }
        const auto table = fft::generate_rfft_pre_post_w<F>(order - 1, paired);
        const F* const weights = table.get();
        if (order == 1) {
            if (weights) throw std::runtime_error("Unexpected order-1 RFFT weights");
            return;
        }
        const size_t real_lanes = std::min(lanes, n / 4);
        if (!weights || !hwy::IsAligned(weights, real_lanes * sizeof(F))) {
            throw std::runtime_error("Missing or misaligned RFFT weights");
        }
        if (n / 2 <= fft::kShortRFFTMaxPackedSize && !paired &&
            weights != fft::kShortRFFTWeights<F>.data() + fft::short_rfft_weight_offset(n / 2)) {
            throw std::runtime_error("Short RFFT weights are not shared");
        }
        if (fft::dispatch_rfft_tag<F>(order - 1, [](auto d) { return hn::Lanes(d); }) != real_lanes) {
            throw std::runtime_error("RFFT packing mismatch");
        }
        const size_t count = ((n / 4 + real_lanes - 1) / real_lanes) * real_lanes;
        for (size_t i = 0; i < count; ++i) {
            const size_t k = i + 1, off = 2 * (i / real_lanes) * real_lanes + i % real_lanes;
            if (k <= n / 4) {
                const auto c = oracle.get(k, n, false), s = oracle.get(k, n, true, true);
                stats.coefficient(weights[off], Reference{c.d * 0.5, c.f * 0.5f}, "stored RFFT cosine", n, k);
                stats.coefficient(weights[off + real_lanes], s, "stored RFFT affine", n, k);
            } else {
                stats.check(weights[off], F{0}, "RFFT padding", n, k);
                stats.check(weights[off + real_lanes], F{0.5}, "RFFT padding", n, k);
            }
        }
        if (paired) {
            // The high block of each pair is stored in ascending bin order.
            const size_t q = n / 8;
            for (size_t i = 0; i < q / 2; i += lanes) {
                for (size_t j = 0; j < 4; ++j) {
                    const size_t base = n / 2 + 8 * i + 2 * j * lanes;
                    for (size_t lane = 0; lane < lanes; ++lane) {
                        const size_t k = (4 - j) * q - i - lanes + lane;
                        const auto c = oracle.get(k, n, false), s = oracle.get(k, n, true, true);
                        stats.coefficient(weights[base + lane], Reference{c.d * 0.5, c.f * 0.5f},
                                          "paired RFFT cosine", n, k);
                        stats.coefficient(weights[base + lanes + lane], s, "paired RFFT affine", n, k);
                    }
                }
            }
        }
    }
}

int main(const int argc, const char* const argv[]) {
    if (argc > 2 || (argc == 2 && std::string(argv[1]) != "--quick")) {
        std::cerr << "usage: zldsp_fft_twiddle_accuracy [--quick]\n";
        return 2;
    }
    try {
        const bool quick = argc == 2;
        Oracle oracle;
        Stats stats;
        primitives(oracle, stats);
        for (unsigned order = 2; order <= (quick ? 12u : 16u); ++order) {
            grid(order, true, oracle, stats);
        }
        for (unsigned order = quick ? 13u : 17u; order <= 30; ++order) {
            grid(order, !quick && (order == 20 || order == 22), oracle, stats);
        }
        for (unsigned order = 2; order <= 12; ++order) {
            folding<float>(order, oracle, stats);
            folding<double>(order, oracle, stats);
        }
        std::vector<unsigned> orders;
        for (unsigned order = 1; order <= (quick ? 14u : 16u); ++order) orders.push_back(order);
        orders.push_back(quick ? 16 : 20);
        for (const auto order : orders) {
            emitted<float>(order, oracle, stats);
            emitted<double>(order, oracle, stats);
            std::cout << "stored tables order " << order << '\n' << std::flush;
        }
        std::cout << "checked=" << stats.checked << " failures=" << stats.wrong
                  << " float_rounding_differences=" << stats.float_rounding_differences
                  << " exact_zero_misses=" << stats.zero_wrong << " max_steps=" << stats.max_steps
                  << " max_abs=" << stats.max_abs << '\n';
        return stats.wrong == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
