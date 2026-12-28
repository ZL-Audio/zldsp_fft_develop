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
    [[nodiscard]] inline DoubleDouble normalize(const double hi, const double lo) noexcept {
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

    [[nodiscard]] inline DoubleDouble multiply(const DoubleDouble a, const DoubleDouble b) noexcept {
        const auto p = product(a.hi, b.hi);
#if HWY_NATIVE_FMA
        const hn::CappedTag<double, 1> d;
        auto tail = hn::Set(d, a.lo * b.lo);
        tail = hn::MulAdd(hn::Set(d, a.hi), hn::Set(d, b.lo), tail);
        tail = hn::MulAdd(hn::Set(d, a.lo), hn::Set(d, b.hi), tail);
        return normalize(p.hi, hn::GetLane(tail) + p.lo);
#else
        const double tail = ((a.lo * b.lo + a.hi * b.lo) + a.lo * b.hi) + p.lo;
        return normalize(p.hi, tail);
#endif
    }

    /**
     * retain the sine residual through the addition before exact scaling
     * @param a first-quadrant anchor
     * @return cos(theta) / 2 and (1 + sin(theta)) / 2
     */
    [[nodiscard]] inline Pair<double> rfft_weights(const Anchor a) noexcept {
        const auto sum = normalize(1.0, a.s.hi);
        const auto shifted = normalize(sum.hi, sum.lo + a.s.lo);
        return {0.5 * a.c.hi, 0.5 * shifted.hi};
    }

    /**
     * form both weights in double before narrowing to float
     * @param a first-quadrant cosine and sine
     * @return cos(theta) / 2 and (1 + sin(theta)) / 2
     */
    [[nodiscard]] inline Pair<float> rfft_weights(const Pair<double> a) noexcept {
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
         * build coarse and fine anchors for orders above kGridOrder
         * @param n power of two, at least 4
         * @param last largest requested index, at most n / 8
         */
        explicit SplitTable(const size_t n, const size_t last) :
            order_(static_cast<unsigned>(std::countr_zero(n))) {
            assert(n >= 4 && std::has_single_bit(n) && last <= n / 8);
            if (order_ <= kGridOrder) {
                return;
            }
            shift_ = (order_ - 3) / 2;
            mask_ = (size_t{1} << shift_) - 1;
            fine_offset_ = (last >> shift_) + 1;
            turns_scale_ = std::ldexp(1.0, -static_cast<int>(order_));
            anchors_.reserve(fine_offset_ + std::min(mask_, last) + 1);
            for (size_t q = 0; q < fine_offset_; ++q) {
                anchors_.push_back(anchor(q << shift_));
            }
            for (size_t r = 0; r <= std::min(mask_, last); ++r) {
                anchors_.push_back(anchor(r));
            }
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
                const auto& a = detail::twiddle::kAnchors[index << (kGridOrder - order_)];
                if constexpr (std::is_same_v<F, float>) {
                    return Pair<double>{a.c.hi, a.s.hi};
                } else {
                    return a;
                }
            }
            const auto& a = anchors_[index >> shift_];
            const auto& b = anchors_[fine_offset_ + (index & mask_)];
            if constexpr (std::is_same_v<F, float>) {
                // combine anchor high words for float storage
                return Pair<double>{a.c.hi * b.c.hi - a.s.hi * b.s.hi, a.s.hi * b.c.hi + a.c.hi * b.s.hi};
            } else {
                if ((index & mask_) == 0) {
                    return a;
                }
                if ((index >> shift_) == 0) {
                    return b;
                }
                return rotate(a, b);
            }
        }

    private:
        /**
         * combine two rotations in double-double precision
         * @param a base anchor
         * @param b rotation to apply
         * @return anchor for the sum of the angles
         */
        [[nodiscard]] static inline Anchor rotate(const Anchor& a, const Anchor& b) noexcept {
            return {add(multiply(a.c, b.c), negate(multiply(a.s, b.s))), add(multiply(a.s, b.c), multiply(a.c, b.s))};
        }

        /**
         * rotate the lower grid root by the residual angle
         * @param index first-octant index
         * @return coarse or fine anchor
         */
        [[nodiscard]] inline Anchor anchor(const size_t index) const noexcept {
            const unsigned coarse_shift = order_ - kGridOrder;
            const auto a = detail::twiddle::kAnchors[index >> coarse_shift];
            const size_t residual = index & ((size_t{1} << coarse_shift) - 1);
            if (residual == 0) {
                return a;
            }
            const double u = static_cast<double>(residual) * turns_scale_;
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
            return rotate(a, {c, s});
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
    inline void generate_radix4(const size_t n, const Write& write) {
        static_assert(harmonics == 2 || harmonics == 3);
        const size_t quarter = n / 4, half_n = n / 2, last = n / 8;
        const SplitTable table(n, last);
        for (size_t k = 0; k <= last; ++k) {
            const auto a = table.octant<F>(k);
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
        }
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
            const SplitTable table(n, last);
            roots_.reserve(last + 1);
            for (size_t k = 0; k <= last; ++k) {
                const auto a = table.octant<F>(k);
                if constexpr (std::is_same_v<F, float>) {
                    roots_.push_back({static_cast<float>(a.c), static_cast<float>(a.s)});
                } else {
                    roots_.push_back({a.c.hi, a.s.hi});
                }
            }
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

HWY_AFTER_NAMESPACE();

#if defined(__clang__) || defined(_MSC_VER)
#pragma float_control(pop)
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#endif
