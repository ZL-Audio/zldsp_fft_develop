#if defined(ZLDSP_FFT_COMMON_STRUCTURE_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef ZLDSP_FFT_COMMON_STRUCTURE_HPP_
#undef ZLDSP_FFT_COMMON_STRUCTURE_HPP_
#else
#define ZLDSP_FFT_COMMON_STRUCTURE_HPP_
#endif

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <hwy/highway.h>

#ifndef ZLDSP_FFT_VECTORCALL
#if defined(_MSC_VER) && (defined(_M_IX86) || defined(_M_X64)) && !defined(_M_ARM64EC)
#define ZLDSP_FFT_VECTORCALL __vectorcall
#else
#define ZLDSP_FFT_VECTORCALL
#endif
#endif

HWY_BEFORE_NAMESPACE();

namespace zldsp::fft::HWY_NAMESPACE::common {
    namespace hn = hwy::HWY_NAMESPACE;

    /**
     * layout between the first and width-4 passes
     * @note each eight-float vector holds the four outputs of butterflies t and t + distance
     */
    enum class Radix4Layout : size_t {
        kNatural = 1,
        kPairedDistance2 = 2,
        kPairedDistance4 = 4,
    };

    /**
     * view of interleaved real and imaginary values
     * @tparam F scalar type, possibly const
     * @note shift() counts scalar elements and advance_complex() counts complex samples
     */
    template <typename F>
    struct AoSPtr {
        F* HWY_RESTRICT interleaved;

        [[nodiscard]] HWY_INLINE constexpr AoSPtr shift(const size_t offset) const noexcept {
            return AoSPtr{interleaved + offset};
        }

        [[nodiscard]] HWY_INLINE constexpr AoSPtr advance_complex(const size_t count) const noexcept {
            return shift(get_complex_offset(count));
        }

        [[nodiscard]] static constexpr size_t get_complex_offset(const size_t offset) noexcept {
            return offset << 1;
        }
    };

    /**
     * view of separate real and imaginary planes
     * @tparam F scalar type, possibly const
     * @note shift() counts scalar elements and advance_complex() counts complex samples
     */
    template <typename F>
    struct SoAPtr {
        F* HWY_RESTRICT real;
        F* HWY_RESTRICT imag;

        [[nodiscard]] HWY_INLINE constexpr SoAPtr shift(const size_t offset) const noexcept {
            return SoAPtr{real + offset, imag + offset};
        }

        [[nodiscard]] HWY_INLINE constexpr SoAPtr advance_complex(const size_t count) const noexcept {
            return shift(get_complex_offset(count));
        }

        [[nodiscard]] static constexpr size_t get_complex_offset(const size_t offset) noexcept {
            return offset;
        }
    };

    /**
     * view of scratch with alternating real and imaginary vectors
     * @tparam F scalar type, possibly const
     * @pre pass scalar offsets to shift() and whole vectors of complex samples to advance_complex()
     */
    template <typename F>
    struct AoSoAPtr {
        F* HWY_RESTRICT data;

        [[nodiscard]] HWY_INLINE constexpr AoSoAPtr shift(const size_t offset) const noexcept {
            return AoSoAPtr{data + offset};
        }

        [[nodiscard]] HWY_INLINE constexpr AoSoAPtr advance_complex(const size_t count) const noexcept {
            return shift(get_complex_offset(count));
        }

        [[nodiscard]] static constexpr size_t get_complex_offset(const size_t offset) noexcept {
            return offset << 1;
        }
    };

    /**
     * load a vector of complex samples
     * @tparam is_forward false to exchange real and imaginary components
     * @tparam D vector tag type
     * @tparam Ptr input view, with aligned scratch allowed only for forward transforms
     * @tparam V vector type
     * @param d vector tag
     * @param ptr first input sample
     * @param r real vector in kernel order
     * @param i imaginary vector in kernel order
     */
    template <bool is_forward, typename D, typename Ptr, typename V>
    HWY_INLINE void load_complex(D d, Ptr ptr, V& r, V& i) noexcept {
        using F = hn::TFromD<D>;
        if constexpr (std::is_same_v<Ptr, AoSoAPtr<const F>>) {
            static_assert(is_forward);
            r = hn::Load(d, ptr.data);
            i = hn::Load(d, ptr.data + hn::MaxLanes(d));
        } else if constexpr (std::is_same_v<Ptr, SoAPtr<F>> || std::is_same_v<Ptr, SoAPtr<const F>>) {
            if constexpr (is_forward) {
                r = hn::LoadU(d, ptr.real);
                i = hn::LoadU(d, ptr.imag);
            } else {
                i = hn::LoadU(d, ptr.real);
                r = hn::LoadU(d, ptr.imag);
            }
        } else {
            if constexpr (is_forward) {
                hn::LoadInterleaved2(d, ptr.interleaved, r, i);
            } else {
                hn::LoadInterleaved2(d, ptr.interleaved, i, r);
            }
        }
    }

    /**
     * store a vector of complex samples
     * @tparam is_forward false to exchange real and imaginary components
     * @tparam D vector tag type
     * @tparam Ptr interleaved or split output view
     * @tparam V vector type
     * @param d vector tag
     * @param ptr first output sample
     * @param r real vector from the kernel
     * @param i imaginary vector from the kernel
     */
    template <bool is_forward, typename D, typename Ptr, typename V>
    HWY_INLINE void ZLDSP_FFT_VECTORCALL store_complex(D d, Ptr ptr, const V r, const V i) noexcept {
        using F = hn::TFromD<D>;
        if constexpr (std::is_same_v<Ptr, SoAPtr<F>>) {
            if constexpr (is_forward) {
                hn::StoreU(r, d, ptr.real);
                hn::StoreU(i, d, ptr.imag);
            } else {
                hn::StoreU(i, d, ptr.real);
                hn::StoreU(r, d, ptr.imag);
            }
        } else {
            if constexpr (is_forward) {
                hn::StoreInterleaved2(r, i, d, ptr.interleaved);
            } else {
                hn::StoreInterleaved2(i, r, d, ptr.interleaved);
            }
        }
    }

    /**
     * load one complex sample
     * @tparam is_forward false to exchange real and imaginary components
     * @tparam F scalar type
     * @tparam Ptr interleaved or split input view
     * @param ptr input sample address
     * @param r real component in kernel order
     * @param i imaginary component in kernel order
     */
    template <bool is_forward, typename F, typename Ptr>
    HWY_INLINE void load_scalar(Ptr ptr, F& r, F& i) noexcept {
        if constexpr (std::is_same_v<Ptr, SoAPtr<F>> || std::is_same_v<Ptr, SoAPtr<const F>>) {
            r = is_forward ? ptr.real[0] : ptr.imag[0];
            i = is_forward ? ptr.imag[0] : ptr.real[0];
        } else {
            r = is_forward ? ptr.interleaved[0] : ptr.interleaved[1];
            i = is_forward ? ptr.interleaved[1] : ptr.interleaved[0];
        }
    }

    /**
     * store one complex sample
     * @tparam is_forward false to exchange real and imaginary components
     * @tparam F scalar type
     * @tparam Ptr interleaved or split output view
     * @param ptr output sample address
     * @param r real component from the kernel
     * @param i imaginary component from the kernel
     */
    template <bool is_forward, typename F, typename Ptr>
    HWY_INLINE void store_scalar(Ptr ptr, const F r, const F i) noexcept {
        if constexpr (std::is_same_v<Ptr, SoAPtr<F>>) {
            ptr.real[0] = is_forward ? r : i;
            ptr.imag[0] = is_forward ? i : r;
        } else {
            ptr.interleaved[0] = is_forward ? r : i;
            ptr.interleaved[1] = is_forward ? i : r;
        }
    }

    /**
     * view a writable complex array as interleaved scalars
     * @tparam F scalar type
     * @param ptr first complex sample
     * @return interleaved view
     */
    template <typename F>
    [[nodiscard]] HWY_INLINE AoSPtr<F> make_aos(std::complex<F>* ptr) noexcept {
        return AoSPtr<F>{reinterpret_cast<F*>(ptr)};
    }

    /**
     * view a read-only complex array as interleaved scalars
     * @tparam F scalar type
     * @param ptr first complex sample
     * @return interleaved view
     */
    template <typename F>
    [[nodiscard]] HWY_INLINE AoSPtr<const F> make_aos(const std::complex<F>* ptr) noexcept {
        return AoSPtr<const F>{reinterpret_cast<const F*>(ptr)};
    }

    /**
     * view a pair of component arrays as split complex samples
     * @tparam F scalar type
     * @param ptr real plane followed by imaginary plane
     * @return split view
     */
    template <typename F>
    [[nodiscard]] HWY_INLINE SoAPtr<F> make_soa(std::array<F*, 2> ptr) noexcept {
        return SoAPtr<F>{ptr[0], ptr[1]};
    }

    /**
     * transpose four rows, splitting the columns across vectors when needed
     * @tparam paired keep each 4x4 transpose in its original 128-bit half
     * @tparam D vector tag type
     * @tparam V vector type
     * @param d vector tag
     * @param v0 input row 0
     * @param v1 input row 1
     * @param v2 input row 2
     * @param v3 input row 3
     * @param r0 transposed vector 0
     * @param r1 transposed vector 1
     * @param r2 transposed vector 2
     * @param r3 transposed vector 3
     */
    template <bool paired = false, typename D, typename V>
    HWY_INLINE void ZLDSP_FFT_VECTORCALL transpose_4x4(D d, V v0, V v1, V v2, V v3, V& r0, V& r1, V& r2,
                                                       V& r3) noexcept {
        static constexpr size_t lanes = hn::MaxLanes(d);
        static constexpr size_t vector_bytes = D{}.MaxBytes();
        static_assert(!paired || lanes == 8);

        const auto t0 = hn::InterleaveLower(d, v0, v1);
        const auto t1 = hn::InterleaveLower(d, v2, v3);
        const auto t2 = hn::InterleaveUpper(d, v0, v1);
        const auto t3 = hn::InterleaveUpper(d, v2, v3);

        if constexpr (lanes == 2) {
            r0 = t0;
            r1 = t1;
            r2 = t2;
            r3 = t3;
        } else if constexpr (lanes == 4) {
            if constexpr (vector_bytes == 32) {
                r0 = hn::ConcatLowerLower(d, t1, t0);
                r1 = hn::ConcatLowerLower(d, t3, t2);
                r2 = hn::ConcatUpperUpper(d, t1, t0);
                r3 = hn::ConcatUpperUpper(d, t3, t2);
            } else {
                hn::Repartition<uint64_t, D> d64;
                r0 = hn::BitCast(d, hn::InterleaveLower(d64, hn::BitCast(d64, t0), hn::BitCast(d64, t1)));
                r1 = hn::BitCast(d, hn::InterleaveUpper(d64, hn::BitCast(d64, t0), hn::BitCast(d64, t1)));
                r2 = hn::BitCast(d, hn::InterleaveLower(d64, hn::BitCast(d64, t2), hn::BitCast(d64, t3)));
                r3 = hn::BitCast(d, hn::InterleaveUpper(d64, hn::BitCast(d64, t2), hn::BitCast(d64, t3)));
            }
        } else if constexpr (lanes == 8) {
            hn::Repartition<uint64_t, D> d64;
            const auto m0 = hn::BitCast(d, hn::InterleaveLower(d64, hn::BitCast(d64, t0), hn::BitCast(d64, t1)));
            const auto m1 = hn::BitCast(d, hn::InterleaveUpper(d64, hn::BitCast(d64, t0), hn::BitCast(d64, t1)));
            const auto m2 = hn::BitCast(d, hn::InterleaveLower(d64, hn::BitCast(d64, t2), hn::BitCast(d64, t3)));
            const auto m3 = hn::BitCast(d, hn::InterleaveUpper(d64, hn::BitCast(d64, t2), hn::BitCast(d64, t3)));
            if constexpr (paired) {
                r0 = m0;
                r1 = m1;
                r2 = m2;
                r3 = m3;
            } else {
                r0 = hn::ConcatLowerLower(d, m1, m0);
                r2 = hn::ConcatUpperUpper(d, m1, m0);
                r1 = hn::ConcatLowerLower(d, m3, m2);
                r3 = hn::ConcatUpperUpper(d, m3, m2);
            }
        }
    }
}

HWY_AFTER_NAMESPACE();

#endif
