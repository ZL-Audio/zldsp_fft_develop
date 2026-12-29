#if defined(ZLDSP_FFT_COMMON_INIT_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef ZLDSP_FFT_COMMON_INIT_HPP_
#undef ZLDSP_FFT_COMMON_INIT_HPP_
#else
#define ZLDSP_FFT_COMMON_INIT_HPP_
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <complex>
#include <cstddef>
#include <memory>
#include <new>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include <hwy/aligned_allocator.h>
#include <hwy/highway.h>

#include "system.hpp"
#include "target.hpp"
#include "twiddle.hpp"

HWY_BEFORE_NAMESPACE();

namespace zldsp::fft::HWY_NAMESPACE::common {
    namespace hn = hwy::HWY_NAMESPACE;

    // signed radix-4 DIF uses digits 0, 1, 2, -1 and shares the first harmonic between the odd arms
    inline constexpr size_t kMacroTwiddleHarmonics = 2;
    inline constexpr size_t kMacroTwiddleScalars = 2 * kMacroTwiddleHarmonics;

    /**
     * layout of one macro DIF stage, with w_stride measured in scalar elements
     * @note tile_width is zero for dense tables and counts positions per tile otherwise
     * @note compact tables store fine vectors followed by two coarse roots per tile
     */
    struct MacroTwiddleStage {
        size_t w_stride = 0;
        size_t tile_width = 0;
    };

    /**
     * get the SIMD-aligned macro twiddle tile width from the L1 data-cache budget
     * @tparam F scalar type
     * @param l1_size data cache size in bytes
     * @return power-of-two tile width, capped at 256 butterfly positions
     */
    template <typename F>
    [[nodiscard]] inline constexpr size_t get_macro_twiddle_tile_width(const size_t l1_size) noexcept {
        // budget one sixth of L1 for the fine factors
        const size_t max_tile_width = l1_size / (6 * kMacroTwiddleScalars * sizeof(F));
        constexpr size_t lanes = hn::MaxLanes(hn::ScalableTag<F>());
        return std::max(lanes, std::min<size_t>(256, std::bit_floor(max_tile_width)));
    }

    /**
     * allocate an aligned array
     * @tparam T element type
     * @param count number of elements to allocate
     * @return owning pointer, or nullptr for an empty array
     * @throws std::bad_alloc if allocation fails
     */
    template <typename T>
    [[nodiscard]] inline hwy::AlignedFreeUniquePtr<T[]> allocate_aligned(const size_t count) {
        // avoid calling Highway with a zero count, which aborts
        if (count == 0) {
            return nullptr;
        }
        auto ptr = hwy::AllocateAligned<T>(count);
        if (!ptr) {
            throw std::bad_alloc{};
        }
        return ptr;
    }

    /**
     * required scratch alignment in bytes
     */
    inline constexpr size_t kScratchAlignment = HWY_ALIGNMENT;

    /**
     * round a scratch element count up to the scratch alignment
     * @tparam F scalar type
     * @param count number of F elements before padding
     * @return aligned element count
     */
    template <typename F>
    [[nodiscard]] inline constexpr size_t align_scratch_count(const size_t count) noexcept {
        constexpr size_t alignment = kScratchAlignment / sizeof(F);
        return (count + alignment - 1) / alignment * alignment;
    }

    /**
     * read-only twiddles backed by static storage or an aligned allocation
     * @tparam F scalar type
     */
    template <typename F>
    class TwiddleTable {
        struct Deleter {
            bool owned = false;

            void operator()(const F* data) const noexcept {
                // the allocator reads its header even before a no-op callback
                if (owned) {
                    hwy::AlignedFreer{}(data);
                }
            }
        };

        std::unique_ptr<const F[], Deleter> data_;

    public:
        TwiddleTable() = default;

        /**
         * reference a precomputed table
         * @param data aligned coefficients with static storage duration
         */
        explicit TwiddleTable(const F* data) noexcept : data_(data) {
        }

        /**
         * take ownership of a generated table
         * @param data coefficients allocated with the default Highway allocator
         */
        explicit TwiddleTable(hwy::AlignedFreeUniquePtr<F[]> data) noexcept : data_(data.release(), Deleter{true}) {
        }

        /**
         * @return aligned coefficients, or nullptr for an empty table
         */
        [[nodiscard]] const F* get() const noexcept {
            return data_.get();
        }
    };

    /**
     * read-only CFFT state with strides and scratch size in scalar elements
     * @tparam F scalar type
     */
    template <typename F>
    struct CFFTState {
        size_t cfft_size = 0;
        size_t cfft_order = 0;

        size_t micro_order = 0;
        TwiddleTable<F> micro_w;
        size_t micro_stride = 0;

        size_t num_macro_stages = 0;
        hwy::AlignedFreeUniquePtr<const F[]> macro_w;
        std::vector<MacroTwiddleStage> macro_stages;
        size_t macro_stride = 0;

        size_t num_micro_ffts = 0;
        size_t transpose_tile_stride = 0;
        std::vector<size_t> radix4_digit_reversal;

        size_t scratch_size = 0;
    };

    inline constexpr size_t kHybridTransposeTileRows = 64;

    /**
     * get cache-line color padding while retaining Highway alignment
     * @tparam F scalar type
     * @param line_size cache line size in bytes
     * @return padding in scalar elements
     */
    template <typename F>
    [[nodiscard]] inline constexpr size_t get_cache_color_padding(const size_t line_size) noexcept {
        const size_t aligned_size = ((line_size + HWY_ALIGNMENT - 1) / HWY_ALIGNMENT) * HWY_ALIGNMENT;
        return aligned_size / sizeof(F);
    }

    /**
     * get padded workspace stride for one CFFT component
     * @tparam F scalar type
     * @param cfft_size number of complex samples
     * @return stride in scalar elements
     */
    template <typename F>
    [[nodiscard]] inline constexpr size_t get_cfft_stride(const size_t cfft_size) noexcept {
        return cfft_size + (64 / sizeof(F)) + 16;
    }

    /**
     * get padding for each terminal-transpose row
     * @tparam F scalar type
     * @return padding in scalar elements
     */
    template <typename F>
    [[nodiscard]] inline constexpr size_t get_transpose_padding() noexcept {
        return 64 / sizeof(std::complex<F>);
    }

    /**
     * split real and imaginary twiddles for a short CFFT kernel
     * @tparam F scalar type
     * @tparam n complex length, either 16 or 32
     */
    template <typename F, size_t n>
    HWY_ALIGN inline constexpr auto kShortCFFTRoots = [] {
        static_assert(n == 16 || n == 32);
        constexpr size_t width = n / 4;
        std::array<F, 6 * width> table{};
        twiddle::generate_radix4<F>(n, [&](const size_t m, const size_t k, const twiddle::Pair<F> p) {
            table[m * width + k] = p.c;
            table[(3 + m) * width + k] = p.s;
        });
        return table;
    }();

    /**
     * select the twiddle-free first pass
     * @param order order of the CFFT, at least 6
     * @return radix 4 for even orders or 8 for odd orders
     */
    [[nodiscard]] inline constexpr size_t stockham_first_radix(const size_t order) noexcept {
        return order % 2 == 0 ? 4 : 8;
    }

    /**
     * count the Stockham passes including the first and last
     * @param order order of the CFFT, at least 6
     * @return pass count
     */
    [[nodiscard]] inline constexpr size_t stockham_num_passes(const size_t order) noexcept {
        return order / 2;
    }

    /**
     * get the twiddle stride for one Stockham radix-4 pass
     * @tparam F scalar type
     * @param width butterfly positions per arm
     * @return twiddle stride in scalar elements
     */
    template <typename F>
    [[nodiscard]] inline constexpr size_t stockham_w_stride(const size_t width) noexcept {
        constexpr size_t lanes = hn::MaxLanes(hn::ScalableTag<F>());
        return 6 * std::max(width, lanes);
    }

    /**
     * count the twiddle scalars in consecutive Stockham passes
     * @tparam F scalar type
     * @param first_width first pass width with twiddles
     * @param last_width inclusive upper bound on the pass width
     * @return total scalar count including lane padding
     */
    template <typename F>
    [[nodiscard]] inline constexpr size_t stockham_w_count(const size_t first_width, const size_t last_width) noexcept {
        size_t count = 0;
        for (size_t width = first_width; width <= last_width; width *= 4) {
            count += stockham_w_stride<F>(width);
        }
        return count;
    }

    inline constexpr size_t kStockhamPrefixMaxWidth = 64;

    /**
     * precomputed Stockham passes in the same SIMD layout as later stages
     * @tparam F scalar type
     * @tparam first_width 4 for even orders or 8 for odd orders
     */
    template <typename F, size_t first_width>
    HWY_ALIGN inline constexpr auto kStockhamPrefix = [] {
        constexpr size_t lanes = hn::MaxLanes(hn::ScalableTag<F>());
        std::array<F, stockham_w_count<F>(first_width, kStockhamPrefixMaxWidth)> table{};
        size_t offset = 0;
        for (size_t width = first_width; width <= kStockhamPrefixMaxWidth; width *= 4) {
            if (width == 4) {
                // the width-4 kernel consumes a full group even with two double lanes
                generate_dense_radix4_w<F, std::max<size_t>(4, lanes)>(width, table.data() + offset);
            } else {
                generate_dense_radix4_w<F, lanes>(width, table.data() + offset);
            }
            offset += stockham_w_stride<F>(width);
        }
        return table;
    }();

    /**
     * prepare radix-4 twiddles in Stockham pass order, skipping the twiddle-free first pass
     * @tparam F scalar type
     * @param order order of the CFFT, at least 6
     * @return a shared prefix or a contiguous table with additional passes
     */
    template <typename F>
    [[nodiscard]] inline TwiddleTable<F> generate_stockham_w(const size_t order) {
        constexpr size_t lanes = hn::MaxLanes(hn::ScalableTag<F>());
        const size_t first_width = stockham_first_radix(order);
        const size_t last_width = (size_t{1} << order) / 4;
        const auto prefix =
            first_width == 4 ? std::span<const F>(kStockhamPrefix<F, 4>) : std::span<const F>(kStockhamPrefix<F, 8>);
        if (last_width <= kStockhamPrefixMaxWidth) {
            return TwiddleTable<F>(prefix.data());
        }

        auto w = allocate_aligned<F>(stockham_w_count<F>(first_width, last_width));
        F* stage = std::copy(prefix.begin(), prefix.end(), w.get());
        for (size_t width = first_width; width <= last_width; width *= 4) {
            if (width > kStockhamPrefixMaxWidth) {
                generate_dense_radix4_w<F, lanes>(width, stage);
                stage += stockham_w_stride<F>(width);
            }
        }
        return TwiddleTable<F>(std::move(w));
    }

    /**
     * lay out and fill twiddles for the macro DIF stages
     * @tparam F scalar type
     * @param order base-2 logarithm of the CFFT length
     * @param num_stages number of radix-4 stages before the leaves
     * @param config cache settings for this plan
     * @param w receives the aligned twiddle table
     * @param stages receives the stride and tile width of each stage
     * @return padded macro workspace stride in scalar elements
     */
    template <typename F>
    inline size_t init_cooley_tukey_cfft_state(const size_t order, const size_t num_stages, const CFFTConfig& config,
                                               hwy::AlignedFreeUniquePtr<F[]>& w,
                                               std::vector<MacroTwiddleStage>& stages) {
        static constexpr hn::ScalableTag<F> d;
        static constexpr size_t lanes = hn::MaxLanes(d);
        const size_t n = static_cast<size_t>(1) << order;
        stages.resize(num_stages);
        size_t tile_width = 0;
        size_t min_compact_order = 0;
        if constexpr (kernels::kCompactMacroTwiddles) {
            tile_width = get_macro_twiddle_tile_width<F>(config.l1_size);
            // keep the smallest hybrid order dense, including inside larger transforms
            min_compact_order = config.hybrid_order + 1;
        }
        {
            for (size_t i = 0; i < num_stages; ++i) {
                const size_t sub_n = n >> (2 * i);
                const size_t width = sub_n >> 2;
                const size_t num_blocks = std::max<size_t>(1, width / lanes);
                auto& stage = stages[i];
                stage = {num_blocks * kMacroTwiddleScalars * lanes, 0};
                if constexpr (kernels::kCompactMacroTwiddles) {
                    if (order - 2 * i >= min_compact_order) {
                        const size_t stage_tile_width = std::min(tile_width, width);
                        const size_t coarse_scalars = kMacroTwiddleScalars * (width / stage_tile_width);
                        // keep every subsequent stage aligned for SIMD loads
                        const size_t compact_stride =
                            kMacroTwiddleScalars * stage_tile_width + ((coarse_scalars + lanes - 1) / lanes) * lanes;
                        stage = {compact_stride, stage_tile_width};
                    }
                }
            }
        }
        {
            size_t w_size = 0;
            for (const auto& stage : stages) {
                w_size += stage.w_stride;
            }
            w = common::allocate_aligned<F>(w_size);
        }
        {
            size_t offset = 0;
            for (size_t i = 0; i < num_stages; ++i) {
                const size_t sub_n = n >> (2 * i);
                const size_t width = sub_n >> 2;
                const auto& stage = stages[i];
                if (stage.tile_width == 0) {
                    generate_dense_radix4_w<F, lanes, kMacroTwiddleHarmonics>(width, w.get() + offset);
                } else {
                    const size_t num_blocks = std::max<size_t>(1, stage.tile_width / lanes);
                    const twiddle::Stage<F> roots(sub_n, kMacroTwiddleHarmonics * (stage.tile_width - 1));
                    for (size_t b = 0; b < num_blocks; ++b) {
                        F* const block = w.get() + offset + b * kMacroTwiddleScalars * lanes;
                        for (size_t l = 0; l < lanes; ++l) {
                            const size_t index = (b * lanes + l) & (width - 1);
                            for (size_t m = 0; m < kMacroTwiddleHarmonics; ++m) {
                                const auto p = roots.forward(index * (m + 1));
                                block[2 * m * lanes + l] = p.c;
                                block[(2 * m + 1) * lanes + l] = p.s;
                            }
                        }
                    }
                    // use the roots at the first position of each tile as its coarse factors
                    F* coarse = w.get() + offset + kMacroTwiddleScalars * stage.tile_width;
                    generate_dense_radix4_w<F, 1, kMacroTwiddleHarmonics>(width / stage.tile_width, coarse);
                }
                offset += stage.w_stride;
            }
        }
        return get_cfft_stride<F>(static_cast<size_t>(1) << order);
    }

    /**
     * map natural output rows to physical DIF leaves by reversing signed radix-4 digits
     * @param num_micro_ffts number of leaves in the transform
     * @param num_macro_stages number of radix-4 digits per row
     * @param radix4_digit_reversal receives the leaf index for each output row
     */
    inline void init_radix4_digit_reversal(const size_t num_micro_ffts, const size_t num_macro_stages,
                                           std::vector<size_t>& radix4_digit_reversal) {
        radix4_digit_reversal.resize(num_micro_ffts);
        for (size_t i = 0; i < num_micro_ffts; ++i) {
            size_t reversed_index = 0;
            size_t index = i;
            for (size_t digit_index = 0; digit_index < num_macro_stages; ++digit_index) {
                const size_t digit = index & 3;
                // arm 3 uses digit -1, so rewrite 4 * j + 3 as 4 * (j + 1) - 1
                // the hybrid tail applies the final carry as a one-bin rotation
                index = (index >> 2) + (digit == 3);
                reversed_index = (reversed_index << 2) | digit;
            }
            radix4_digit_reversal[i] = reversed_index;
        }
    }

    /**
     * initialize the Stockham passes and any macro stages
     * @pre the CFFT order and leaf order are at least 6
     * @tparam F scalar type
     * @param state CFFT dimensions, receives the tables and scratch layout
     * @param config leaf order and cache settings for this plan
     */
    template <typename F>
    inline void init_stockham_cfft_state(CFFTState<F>& state, const CFFTConfig& config) {
        const size_t cfft_order = state.cfft_order;
        state.num_macro_stages = (cfft_order - state.micro_order) / 2;
        const size_t micro_fft_size = size_t{1} << state.micro_order;
        state.micro_stride = get_cfft_stride<F>(micro_fft_size);
        state.micro_w = generate_stockham_w<F>(state.micro_order);
        if (state.num_macro_stages == 0) {
            // two alternating buffers, each holding a real and an imaginary component
            state.scratch_size = 4 * state.micro_stride;
            return;
        }

        hwy::AlignedFreeUniquePtr<F[]> macro_w;
        state.macro_stride =
            init_cooley_tukey_cfft_state(cfft_order, state.num_macro_stages, config, macro_w, state.macro_stages);
        state.macro_w = std::move(macro_w);
        state.num_micro_ffts = size_t{1} << (cfft_order - state.micro_order);
        const size_t tile_rows = std::min(kHybridTransposeTileRows, state.num_micro_ffts);
        state.transpose_tile_stride =
            tile_rows * (micro_fft_size + get_transpose_padding<F>()) + get_cache_color_padding<F>(config.line_size);

        // hybrid scratch holds the macro leaves, both tile planes, and one reusable micro buffer
        state.scratch_size = 2 * state.macro_stride + 2 * state.transpose_tile_stride + 2 * state.micro_stride;
        init_radix4_digit_reversal(state.num_micro_ffts, state.num_macro_stages, state.radix4_digit_reversal);
    }

    /**
     * initialize twiddle factors and the scratch layout for CFFT
     * @tparam F scalar type
     * @param cfft_order base-2 logarithm of the CFFT length
     * @param config leaf order and cache settings for this plan
     * @return initialized CFFT state
     */
    template <typename F>
    [[nodiscard]] inline CFFTState<F> make_cfft_state(const size_t cfft_order, const CFFTConfig& config) {
        CFFTState<F> state;
        state.cfft_order = cfft_order;
        state.cfft_size = size_t{1} << cfft_order;
        state.micro_order = config.micro_order;
        if (cfft_order < 6) {
            if (cfft_order >= 4) {
                state.micro_w =
                    TwiddleTable<F>(cfft_order == 4 ? kShortCFFTRoots<F, 16>.data() : kShortCFFTRoots<F, 32>.data());
            }
            return state;
        }

        init_stockham_cfft_state(state, config);
        return state;
    }

    /**
     * select the decomposition and initialize a standalone CFFT plan
     * @tparam F scalar type
     * @param cfft_order base-2 logarithm of the complex length
     * @return initialized CFFT state
     */
    template <typename F>
    [[nodiscard]] inline CFFTState<F> make_cfft_state(const size_t cfft_order) {
        return make_cfft_state<F>(cfft_order, get_cfft_config<F>(cfft_order));
    }

    /**
     * select a vector width shared by RFFT weights and processing
     * @tparam F scalar type
     * @tparam Func callback type
     * @param cfft_order order of the packed CFFT
     * @param func callback accepting the selected vector tag
     * @return result of func(tag)
     */
    template <typename F, typename Func>
    HWY_INLINE auto dispatch_rfft_tag(const size_t cfft_order, Func&& func) noexcept {
        switch (cfft_order) {
        case 0:
        case 1:
            return func(hn::CappedTag<F, 1>());
        case 2:
            return func(hn::CappedTag<F, 2>());
        case 3:
            return func(hn::CappedTag<F, 4>());
        case 4:
            return func(hn::CappedTag<F, 8>());
        default:
            return func(hn::ScalableTag<F>());
        }
    }

    /**
     * pack the existing RFFT weights in the order consumed by the paired Stockham last pass
     * @tparam F scalar type
     * @param m packed CFFT length
     * @param w ordinary RFFT weights in bin order
     * @param packed m extra scalars following the ordinary weights
     */
    template <typename F>
    inline void pack_stockham_rfft_weights(const size_t m, const F* w, F* packed) noexcept {
        constexpr size_t lanes = hn::MaxLanes(hn::ScalableTag<F>());
        const size_t q = m / 4;
        HWY_DASSERT(q % (2 * lanes) == 0);
        for (size_t k = 1; k <= q / 2; ++k) {
            const size_t block = (k - 1) / lanes;
            const size_t lane = lanes - 1 - (k - 1) % lanes;
            for (size_t j = 0; j < 4; ++j) {
                // reflecting bin j * q + k about m / 2 reverses the lanes and negates only the cosine
                const size_t bin = j * q + k;
                const size_t src = rfft_weight_offset(j < 2 ? bin : m - bin, lanes);
                const size_t dst = (4 * block + j) * 2 * lanes + lane;
                packed[dst] = j < 2 ? -w[src] : w[src];
                packed[dst + lanes] = w[src + lanes];
            }
        }
    }

    inline constexpr size_t kShortRFFTMaxPackedSize = 32;

    /**
     * locate a packed RFFT weight block, largest first to preserve SIMD alignment without padding
     * @param m packed complex length, a power of two from 2 through 32
     * @return scalar offset of the first weight
     */
    [[nodiscard]] inline constexpr size_t short_rfft_weight_offset(const size_t m) noexcept {
        return 2 * (kShortRFFTMaxPackedSize - m);
    }

    /**
     * ordinary weights for packed sizes m = 32, 16, ..., 2
     * @tparam F scalar type
     */
    template <typename F>
    HWY_ALIGN inline constexpr auto kShortRFFTWeights = [] {
        constexpr size_t full = hn::MaxLanes(hn::ScalableTag<F>());
        std::array<F, 2 * kShortRFFTMaxPackedSize - 2> table{};
        for (size_t m = 2; m <= kShortRFFTMaxPackedSize; m *= 2) {
            fill_rfft_weights(m, std::min(m / 2, full), table.data() + short_rfft_weight_offset(m));
        }
        return table;
    }();

    /**
     * generate weights shared by forward and backward RFFTs
     * @tparam F scalar type
     * @param cfft_order order of the packed CFFT
     * @param paired append weights for the paired Stockham forward pass
     * @return precomputed or generated weights, empty for a two-point RFFT
     */
    template <typename F>
    [[nodiscard]] inline TwiddleTable<F> generate_rfft_pre_post_w(const size_t cfft_order, const bool paired = false) {
        const size_t cfft_size = static_cast<size_t>(1) << cfft_order;
        const size_t num_elements = cfft_size / 2;
        if (num_elements == 0) {
            return {};
        }
        const size_t lanes = dispatch_rfft_tag<F>(cfft_order, [](auto d) HWY_ATTR {
            return hn::Lanes(d);
        });
        const bool pack_paired = kernels::kPairedStockhamRFFT && paired;
        constexpr size_t full = hn::MaxLanes(hn::ScalableTag<F>());
        if (cfft_size <= kShortRFFTMaxPackedSize && !pack_paired && lanes == std::min(num_elements, full)) {
            return TwiddleTable<F>(kShortRFFTWeights<F>.data() + short_rfft_weight_offset(cfft_size));
        }

        const size_t num_blocks = (num_elements + lanes - 1) / lanes;
        const size_t w_size = num_blocks * lanes * 2;
        auto w = allocate_aligned<F>(w_size + (pack_paired ? cfft_size : 0));
        fill_rfft_weights(cfft_size, lanes, w.get());
        for (size_t k = num_elements + 1; k <= num_blocks * lanes; ++k) {
            const size_t offset = rfft_weight_offset(k, lanes);
            w[offset] = F{0};
            w[offset + lanes] = F{0.5};
        }
        if (pack_paired) {
            HWY_DASSERT(w_size == cfft_size);
            pack_stockham_rfft_weights(cfft_size, w.get(), w.get() + w_size);
        }
        return TwiddleTable<F>(std::move(w));
    }
}

HWY_AFTER_NAMESPACE();

#endif
