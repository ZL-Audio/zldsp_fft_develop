#if defined(ZLDSP_FFT_COMMON_TWIDDLE_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef ZLDSP_FFT_COMMON_TWIDDLE_HPP_
#undef ZLDSP_FFT_COMMON_TWIDDLE_HPP_
#else
#define ZLDSP_FFT_COMMON_TWIDDLE_HPP_
#endif

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <type_traits>
#include <utility>
#include <vector>

#include <hwy/highway.h>

#include "twiddle_constants.hpp"

// preserve intermediate rounding while allowing explicit FMAs
// use fast-honor-pragmas with Clang as described in tools/twiddle/README.md
#if defined(__clang__)
#pragma float_control(precise, on, push)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma float_control(precise, on, push)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("no-fast-math", "fp-contract=off")
#endif

HWY_BEFORE_NAMESPACE();

namespace zldsp::fft::HWY_NAMESPACE::common::twiddle {
    namespace hn = hwy::HWY_NAMESPACE;
    using detail::twiddle::Anchor;
    using detail::twiddle::DoubleDouble;

    /**
     * components of a complex root or a pair of RFFT weights
     * @tparam F component type
     */
    template <typename F>
    struct Pair {
        F c, s;
    };

    /**
     * split a sum with TwoSum
     * @pre round to nearest with normal intermediates or zeros
     * @param a first addend
     * @param b second addend
     * @return rounded sum and its residual
     * @see error-free transformations in Ogita, Rump and Oishi (2005), doi:10.1137/030601818
     */
    [[nodiscard]] inline DoubleDouble two_sum(const double a, const double b) noexcept {
        const double hi = a + b;
        const double v = hi - a;
        return {hi, (a - (hi - v)) + (b - v)};
    }

    /**
     * renormalize a double-double value with FastTwoSum
     * @param hi leading term
     * @param lo correction no larger in magnitude than hi
     * @return rounded sum and its residual
     */
    [[nodiscard]] inline constexpr DoubleDouble normalize(const double hi, const double lo) noexcept {
        const double sum = hi + lo;
        return {sum, lo - (sum - hi)};
    }

    [[nodiscard]] inline DoubleDouble add(const DoubleDouble a, const DoubleDouble b) noexcept {
        const auto sum = two_sum(a.hi, b.hi);
        return normalize(sum.hi, sum.lo + (a.lo + b.lo));
    }

    [[nodiscard]] inline DoubleDouble negate(const DoubleDouble a) noexcept {
        return {-a.hi, -a.lo};
    }

    /**
     * split a product with TwoProduct
     * @pre round to nearest with normal intermediates or zeros
     * @param a first factor
     * @param b second factor
     * @return rounded product and its residual
     */
    [[nodiscard]] inline DoubleDouble product(const double a, const double b) noexcept {
        const double hi = a * b;
#if HWY_NATIVE_FMA
        // use the dispatched target's native FMA with a scalar lane
        const hn::CappedTag<double, 1> d;
        const double lo = hn::GetLane(hn::MulAdd(hn::Set(d, a), hn::Set(d, b), hn::Set(d, -hi)));
#else
        // use Dekker splitting with 2^27 + 1 to avoid software FMA on SSE2 and SSE4
        constexpr double splitter = 0x1.0000002p+27;
        const double ac = splitter * a, bc = splitter * b;
        const double ah = ac - (ac - a), bh = bc - (bc - b);
        const double al = a - ah, bl = b - bh;
        const double lo = ((ah * bh - hi) + ah * bl + al * bh) + al * bl;
#endif
        return {hi, lo};
    }

    /**
     * multiply two double-double values
     * @tparam renormalize false to defer normalization to the following addition
     * @param a first factor
     * @param b second factor
     * @return leading product and its correction
     */
    template <bool renormalize = true>
    [[nodiscard]] inline DoubleDouble multiply(const DoubleDouble a, const DoubleDouble b) noexcept {
        const auto p = product(a.hi, b.hi);
#if HWY_NATIVE_FMA
        const hn::CappedTag<double, 1> d;
        auto tail = hn::Set(d, a.lo * b.lo);
        tail = hn::MulAdd(hn::Set(d, a.hi), hn::Set(d, b.lo), tail);
        tail = hn::MulAdd(hn::Set(d, a.lo), hn::Set(d, b.hi), tail);
        const double lo = hn::GetLane(tail) + p.lo;
#else
        const double lo = ((a.lo * b.lo + a.hi * b.lo) + a.lo * b.hi) + p.lo;
#endif
        if constexpr (renormalize) {
            return normalize(p.hi, lo);
        } else {
            return {p.hi, lo};
        }
    }

    /**
     * retain the sine residual through the addition before exact scaling
     * @param a first-quadrant anchor
     * @return cos(theta) / 2 and (1 + sin(theta)) / 2
     */
    [[nodiscard]] inline constexpr Pair<double> rfft_weights(const Anchor a) noexcept {
        const auto sum = normalize(1.0, a.s.hi);
        const auto shifted = normalize(sum.hi, sum.lo + a.s.lo);
        return {0.5 * a.c.hi, 0.5 * shifted.hi};
    }

    /**
     * form both weights in double before narrowing to float
     * @param a first-quadrant cosine and sine
     * @return cos(theta) / 2 and (1 + sin(theta)) / 2
     */
    [[nodiscard]] inline constexpr Pair<float> rfft_weights(const Pair<double> a) noexcept {
        return {static_cast<float>(0.5 * a.c), static_cast<float>(0.5 * (1.0 + a.s))};
    }

    /**
     * first-octant roots from the embedded grid or split tables
     */
    class SplitTable {
        static constexpr unsigned kGridOrder = 10;
        static_assert(std::extent_v<decltype(detail::twiddle::kAnchors)> == (size_t{1} << (kGridOrder - 3)) + 1);

    public:
        /**
         * build fine anchors and any coarse anchors missing from the embedded grid
         * @param n power of two, at least 4
         * @param last largest requested index, at most n / 8
         */
        explicit SplitTable(const size_t n, const size_t last) :
            order_(static_cast<unsigned>(std::countr_zero(n))) {
            assert(n >= 4 && std::has_single_bit(n) && last <= n / 8);
            if (order_ <= kGridOrder) {
                return;
            }
            const unsigned grid_shift = order_ - kGridOrder;
            shift_ = std::min((order_ - 3) / 2, grid_shift);
            mask_ = (size_t{1} << shift_) - 1;
            fine_offset_ = shift_ == grid_shift ? 0 : (last >> shift_) + 1;
            turns_scale_ = std::ldexp(1.0, -static_cast<int>(order_));
            const size_t fine_count = std::min(mask_, last) + 1;
            anchors_.reserve(fine_offset_ + fine_count);
            append_anchors(fine_offset_, shift_);
            append_anchors(fine_count, 0);
        }

        /**
         * get a first-octant root
         * @tparam F twiddle storage type
         * @param index root index from 0 through last
         * @return a pair of doubles for float storage or a full anchor for double storage
         */
        template <typename F>
        [[nodiscard]] inline auto octant(const size_t index) const noexcept {
            static_assert(std::is_same_v<F, float> || std::is_same_v<F, double>);
            if (order_ <= kGridOrder) {
                return grid_root<F>(index << (kGridOrder - order_));
            }
            const size_t q = index >> shift_, r = index & mask_;
            return combine<F>(coarse_anchors()[q], anchors_[fine_offset_ + r], q, r);
        }

        /**
         * emit first-octant roots in increasing index order
         * @tparam F twiddle storage type
         * @tparam Write callback type
         * @param n power of two, at least 4
         * @param last inclusive upper bound, at most n / 8
         * @param write receives each index and root before narrowing
         */
        template <typename F, typename Write>
        static inline constexpr void generate(const size_t n, const size_t last, const Write& write) {
            static_assert(std::is_same_v<F, float> || std::is_same_v<F, double>);
            assert(n >= 4 && std::has_single_bit(n) && last <= n / 8);
            if (n <= (size_t{1} << kGridOrder)) {
                const unsigned shift = kGridOrder - static_cast<unsigned>(std::countr_zero(n));
                for (size_t k = 0; k <= last; ++k) {
                    write(k, grid_root<F>(k << shift));
                }
                return;
            }
            SplitTable(n, last).visit<F>(last, write);
        }

    private:
        template <typename F>
        [[nodiscard]] static inline constexpr auto grid_root(const size_t index) noexcept {
            const auto& a = detail::twiddle::kAnchors[index];
            if constexpr (std::is_same_v<F, float>) {
                return Pair<double>{a.c.hi, a.s.hi};
            } else {
                return a;
            }
        }

        [[nodiscard]] const Anchor* coarse_anchors() const noexcept {
            return fine_offset_ == 0 ? detail::twiddle::kAnchors : anchors_.data();
        }

        template <typename F>
        [[nodiscard]] static inline auto combine(const Anchor& a, const Anchor& b, const size_t q,
                                                 const size_t r) noexcept {
            if constexpr (std::is_same_v<F, float>) {
                return Pair<double>{a.c.hi * b.c.hi - a.s.hi * b.s.hi, a.s.hi * b.c.hi + a.c.hi * b.s.hi};
            } else {
                if (r == 0) {
                    return a;
                }
                return q == 0 ? b : rotate(a, b);
            }
        }

        // reuse one coarse rotation per group of fine roots
        template <typename F, typename Write>
        void visit(const size_t last, const Write& write) const {
            const auto* const coarse = coarse_anchors();
            const auto* const fine = anchors_.data() + fine_offset_;
            const size_t width = mask_ + 1;
            for (size_t i = 0; i <= last; i += width) {
                const size_t q = i >> shift_;
                const auto& a = coarse[q];
                const size_t stop = std::min(mask_, last - i);
                for (size_t j = 0; j <= stop; ++j) {
                    write(i + j, combine<F>(a, fine[j], q, j));
                }
            }
        }

        /**
         * combine two rotations in double-double precision
         * @param a base anchor
         * @param b rotation to apply
         * @return anchor for the sum of the angles
         */
        [[nodiscard]] static inline Anchor rotate(const Anchor& a, const Anchor& b) noexcept {
            // first-octant sums allow normalization after the two products are combined
            return {add(multiply<false>(a.c, b.c), negate(multiply<false>(a.s, b.s))),
                    add(multiply<false>(a.s, b.c), multiply<false>(a.c, b.s))};
        }

        /**
         * evaluate a power-of-two root below the first nonzero grid point
         * @param index positive root index less than n / 1024
         * @return compensated cosine and sine
         */
        [[nodiscard]] inline Anchor seed(const size_t index) const noexcept {
            assert(std::has_single_bit(index) && index < (size_t{1} << (order_ - kGridOrder)));
            const double u = static_cast<double>(index) * turns_scale_;
            const auto t = multiply({u, 0.0}, detail::twiddle::kTau);
            const auto z = multiply(t, t);
            auto ps = detail::twiddle::kSinResidual[4];
            auto pc = detail::twiddle::kCosResidual[4];
            for (int j = 3; j >= 0; --j) {
                ps = add(multiply(z, ps), detail::twiddle::kSinResidual[j]);
                pc = add(multiply(z, pc), detail::twiddle::kCosResidual[j]);
            }
            const auto s = add(t, multiply(multiply(t, z), ps));
            const auto c = add({1.0, 0.0}, multiply(z, pc));
            return {c, s};
        }

        /**
         * append a coarse or fine sequence using previously computed rotations
         * @param count number of anchors including the identity
         * @param step base-2 logarithm of the index stride
         */
        void append_anchors(const size_t count, const unsigned step) {
            const size_t start = anchors_.size();
            const unsigned gap = order_ - kGridOrder;
            const size_t mask = (size_t{1} << gap) - 1;
            for (size_t j = 0; j < count; ++j) {
                const size_t index = j << step;
                if ((index & mask) == 0) {
                    anchors_.push_back(detail::twiddle::kAnchors[index >> gap]);
                } else if (std::has_single_bit(j)) {
                    anchors_.push_back(seed(index));
                } else {
                    // clearing the lowest set bit gives two earlier entries
                    const size_t rest = j & (j - 1);
                    const size_t bit = j - rest;
                    anchors_.push_back(rotate(anchors_[start + rest], anchors_[start + bit]));
                }
            }
        }

        unsigned order_, shift_ = 0;
        size_t mask_ = 0, fine_offset_ = 0;
        double turns_scale_ = 0.0;
        std::vector<Anchor> anchors_;
    };

    /**
     * generate radix-4 twiddle factors from first-octant roots
     * @tparam F twiddle storage type
     * @tparam harmonics number of roots per position (2 for macro DIF, 3 for Stockham)
     * @tparam Write callback type
     * @param n power-of-two stage size of at least 4
     * @param write receives the forward root p at index (m + 1) * k as write(m, k, p)
     */
    template <typename F, size_t harmonics = 3, typename Write>
    inline constexpr void generate_radix4(const size_t n, const Write& write) {
        static_assert(harmonics == 2 || harmonics == 3);
        const size_t quarter = n / 4, half_n = n / 2, last = n / 8;
        SplitTable::generate<F>(n, last, [&](const size_t k, const auto a) {
            Pair<F> p;
            if constexpr (std::is_same_v<F, float>) {
                p = {static_cast<float>(a.c), static_cast<float>(a.s)};
            } else {
                p = {a.c.hi, a.s.hi};
            }
            // skip duplicate reflections at 0 and pi/4
            const bool reflect = k != 0 && k != last;
            write(0, k, Pair<F>{p.c, -p.s});
            if (reflect) {
                write(0, quarter - k, Pair<F>{p.s, -p.c});
            }
            // all four phases share the parity of k for n >= 8
            if ((k & 1) == 0) {
                write(1, k / 2, Pair<F>{p.c, -p.s});
                if (quarter > 1) {
                    write(1, (quarter + k) / 2, Pair<F>{-p.s, -p.c});
                }
                if (reflect) {
                    write(1, (quarter - k) / 2, Pair<F>{p.s, -p.c});
                    write(1, (half_n - k) / 2, Pair<F>{-p.c, -p.s});
                }
            }
            if constexpr (harmonics == 3) {
                const auto third = [&](const size_t j, const Pair<F> value) {
                    write(2, j / 3, value);
                    if (reflect) {
                        // swap real and imaginary parts at phase 3 * quarter - j
                        write(2, quarter - j / 3, Pair<F>{value.s, value.c});
                    }
                };
                // exactly one phase is divisible by 3 because quarter is coprime to 3
                if (k % 3 == 0) {
                    third(k, {p.c, -p.s});
                } else if ((quarter + k) % 3 == 0) {
                    third(quarter + k, {-p.s, -p.c});
                } else {
                    third(half_n + k, {-p.c, p.s});
                }
            }
        });
    }

    /**
     * forward roots for a macro stage with compact twiddles
     * @tparam F twiddle storage type
     */
    template <typename F>
    class Stage {
    public:
        /**
         * cache first-octant roots shared across harmonics
         * @param n power-of-two stage size of at least 4
         * @param max_index largest index including the harmonic multiplier
         */
        explicit Stage(const size_t n, const size_t max_index) :
            n_(n) {
            const size_t last = std::min(n / 8, max_index);
            roots_.reserve(last + 1);
            SplitTable::generate<F>(n, last, [&](const size_t, const auto a) {
                if constexpr (std::is_same_v<F, float>) {
                    roots_.push_back({static_cast<float>(a.c), static_cast<float>(a.s)});
                } else {
                    roots_.push_back({a.c.hi, a.s.hi});
                }
            });
        }

        /**
         * recover a forward root by reflecting the cached first octant
         * @param index root index from 0 through max_index
         * @return real and imaginary parts of exp(-2 pi i index / n)
         */
        [[nodiscard]] inline Pair<F> forward(const size_t index) const noexcept {
            const size_t quarter = n_ / 4, half_n = n_ / 2;
            size_t k = index & (quarter - 1);
            const bool reflect = k > quarter / 2;
            if (reflect) {
                k = quarter - k;
            }
            auto p = roots_[k];
            if (reflect != static_cast<bool>(index & quarter)) {
                std::swap(p.c, p.s);
            }
            if ((index + quarter) & half_n) {
                p.c = -p.c;
            }
            if (!(index & half_n)) {
                p.s = -p.s;
            }
            return p;
        }

    private:
        size_t n_;
        std::vector<Pair<F>> roots_;
    };
}

// matching floating-point settings allow the table writers to inline
namespace zldsp::fft::HWY_NAMESPACE::common {
    /**
     * generate dense radix-4 twiddle factors directly into SIMD blocks
     * @tparam F scalar type
     * @tparam lanes number of positions in each vector block
     * @tparam harmonics number of roots per position (2 for macro DIF, 3 for Stockham)
     * @param width butterfly positions per arm
     * @param w space for 2 * harmonics * max(width, lanes) scalars
     */
    template <typename F, size_t lanes, size_t harmonics = 3>
    inline constexpr void generate_dense_radix4_w(const size_t width, F* const w) {
        const auto write = [&](const size_t m, const size_t k, const twiddle::Pair<F> p) {
            const size_t offset = ((k / lanes) * harmonics + m) * 2 * lanes + k % lanes;
            w[offset] = p.c;
            w[offset + lanes] = p.s;
        };
        twiddle::generate_radix4<F, harmonics>(width << 2, write);
        // repeat small stages to fill SIMD lanes
        for (size_t k = width; k < lanes; ++k) {
            for (size_t m = 0; m < harmonics; ++m) {
                w[2 * m * lanes + k] = w[2 * m * lanes + (k & (width - 1))];
                w[(2 * m + 1) * lanes + k] = w[(2 * m + 1) * lanes + (k & (width - 1))];
            }
        }
    }

    /**
     * locate a bin in alternating cosine and shifted sine vectors
     * @param bin positive bin index starting at 1
     * @param lanes number of weights per vector
     * @return scalar offset of the cosine weight
     */
    [[nodiscard]] HWY_INLINE constexpr size_t rfft_weight_offset(const size_t bin, const size_t lanes) noexcept {
        const size_t i = bin - 1;
        return i + (i & (size_t{0} - lanes));
    }

    /**
     * write the ordinary RFFT weights from first-octant roots and their reflections
     * @tparam F scalar type
     * @param cfft_size packed complex length, at least 2
     * @param lanes weights per vector
     * @param w destination in alternating cosine and shifted sine vectors
     */
    template <typename F>
    inline constexpr void fill_rfft_weights(const size_t cfft_size, const size_t lanes, F* const w) {
        const size_t rfft_size = cfft_size << 1;
        const size_t num_elements = cfft_size / 2;
        const auto write = [&](const size_t index, const twiddle::Pair<F> p) {
            const size_t offset = rfft_weight_offset(index, lanes);
            w[offset] = p.c;
            w[offset + lanes] = p.s;
        };
        twiddle::SplitTable::generate<F>(rfft_size, num_elements / 2, [&](const size_t k, const auto a) {
            if (k != 0) {
                write(k, twiddle::rfft_weights(a));
            }
            if (k != num_elements - k) {
                write(num_elements - k, twiddle::rfft_weights(decltype(a){a.s, a.c}));
            }
        });
    }
}

HWY_AFTER_NAMESPACE();

#if defined(__clang__) || defined(_MSC_VER)
#pragma float_control(pop)
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#endif
