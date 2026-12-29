#if defined(ZLDSP_FFT_COMMON_SYSTEM_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef ZLDSP_FFT_COMMON_SYSTEM_HPP_
#undef ZLDSP_FFT_COMMON_SYSTEM_HPP_
#else
#define ZLDSP_FFT_COMMON_SYSTEM_HPP_
#endif

#include <algorithm>
#include <bit>
#include <cstddef>
#include <vector>

#include <hwy/highway.h>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#include <sys/types.h>
#elif defined(__linux__)
#include <unistd.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

HWY_BEFORE_NAMESPACE();

namespace zldsp::fft::HWY_NAMESPACE::common {
#if defined(_WIN32)
    /**
     * find the first data or unified cache at the requested level
     * @param level cache level
     * @return cache descriptor, or an empty descriptor on failure
     */
    [[nodiscard]] inline CACHE_DESCRIPTOR get_cache_descriptor(const BYTE level) {
        DWORD bytes = 0;
        if (GetLogicalProcessorInformation(nullptr, &bytes) || GetLastError() != ERROR_INSUFFICIENT_BUFFER) {
            return {};
        }
        using Info = SYSTEM_LOGICAL_PROCESSOR_INFORMATION;
        std::vector<Info> buffer(bytes / sizeof(Info));
        if (!GetLogicalProcessorInformation(buffer.data(), &bytes)) {
            return {};
        }
        for (const auto& info : buffer) {
            if (info.Relationship == RelationCache && info.Cache.Level == level &&
                (info.Cache.Type == CacheData || info.Cache.Type == CacheUnified)) {
                return info.Cache;
            }
        }
        return {};
    }
#endif

    /**
     * get the data cache line size
     * @return line size in bytes, defaulting to 64
     */
    [[nodiscard]] inline size_t get_cache_line_size() {
        size_t line_size = 64;
#if defined(__APPLE__)
        size_t size = sizeof(line_size);
        if (sysctlbyname("hw.cachelinesize", &line_size, &size, nullptr, 0) != 0 || line_size == 0) {
            return 64;
        }
#elif defined(__linux__) && defined(_SC_LEVEL1_DCACHE_LINESIZE)
        const long size = sysconf(_SC_LEVEL1_DCACHE_LINESIZE);
        if (size > 0) {
            line_size = static_cast<size_t>(size);
        }
#elif defined(_WIN32)
        const auto cache = get_cache_descriptor(1);
        if (cache.LineSize != 0) {
            line_size = cache.LineSize;
        }
#endif
        return line_size;
    }

    /**
     * get the L1 data cache size
     * @return size in bytes, defaulting to 32 KiB
     */
    [[nodiscard]] inline size_t get_l1d_cache_size() {
        size_t l1d_size = 32768;
#if defined(__APPLE__)
        size_t size = sizeof(l1d_size);
        if (sysctlbyname("hw.l1dcachesize", &l1d_size, &size, nullptr, 0) != 0 || l1d_size == 0) {
            return 32768;
        }
#elif defined(__linux__) && defined(_SC_LEVEL1_DCACHE_SIZE)
        const long size = sysconf(_SC_LEVEL1_DCACHE_SIZE);
        if (size > 0) {
            l1d_size = static_cast<size_t>(size);
        }
#elif defined(_WIN32)
        const auto cache = get_cache_descriptor(1);
        if (cache.Size != 0) {
            l1d_size = cache.Size;
        }
#endif
        return l1d_size;
    }

    /**
     * get the L2 cache size
     * @return size in bytes, defaulting to 256 KiB
     */
    [[nodiscard]] inline size_t get_l2_cache_size() {
        size_t l2_size = 262144;
#if defined(__APPLE__)
        size_t size = sizeof(l2_size);
        sysctlbyname("hw.l2cachesize", &l2_size, &size, nullptr, 0);
#elif defined(__linux__) && defined(_SC_LEVEL2_CACHE_SIZE)
        const long size = sysconf(_SC_LEVEL2_CACHE_SIZE);
        if (size > 0) {
            l2_size = static_cast<size_t>(size);
        }
#elif defined(_WIN32)
        const auto cache = get_cache_descriptor(2);
        if (cache.Size != 0) {
            l2_size = cache.Size;
        }
#endif
        return l2_size;
    }

    /**
     * cache-dependent settings used only while constructing a plan
     * @note hybrid_order is zero when cache queries are skipped
     */
    struct CFFTConfig {
        size_t micro_order;
        size_t hybrid_order = 0;
        size_t l1_size = 0;
        size_t line_size = 0;
    };

    /**
     * select the Stockham leaf order and read each required cache property once
     * @note orders up to 9 use the Stockham path without any cache queries
     * @tparam F scalar type
     * @param cfft_order base-2 logarithm of the complex length, packed for RFFT
     * @return leaf order, first hybrid order and cache sizes in bytes for hybrid plans
     */
    template <typename F>
    [[nodiscard]] inline constexpr CFFTConfig get_cfft_config(const size_t cfft_order) {
        if (cfft_order <= 9) {
            return {cfft_order};
        }

#if defined(_WIN32)
        const auto cache = get_cache_descriptor(1);
        const size_t l1_size = cache.Size != 0 ? cache.Size : 32768;
#else
        const size_t l1_size = get_l1d_cache_size();
#endif
        // keep both leaf parities at order 6 or above
        const size_t max_l1_elements = std::max<size_t>(128, l1_size / (8 * sizeof(F)));
        const size_t max_l1_order = std::bit_width(max_l1_elements) - 1;
        const size_t hybrid_order = max_l1_order + 3;
        if (cfft_order < hybrid_order) {
            return {cfft_order, hybrid_order};
        }

        // radix-4 stages preserve order parity
        const size_t micro_order = max_l1_order - (cfft_order - max_l1_order) % 2;
#if defined(_WIN32)
        const size_t line_size = cache.LineSize != 0 ? cache.LineSize : 64;
#else
        const size_t line_size = get_cache_line_size();
#endif
        return {micro_order, hybrid_order, l1_size, line_size};
    }
}

HWY_AFTER_NAMESPACE();

#endif
