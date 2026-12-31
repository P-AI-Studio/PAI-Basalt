#pragma once

#include <cstdint>
#include <cstdlib>
#include <string>

namespace basalt::models::qwen35 {

inline uint64_t startup_margin_bytes(uint64_t total_vram = 0) {
    if (const char* s = std::getenv("BASALT_LOAD_MARGIN_MIB"); s && *s) {
        char* end = nullptr;
        const long long mib = std::strtoll(s, &end, 10);
        if (end && *end == '\0' && mib >= 0) return (uint64_t) mib << 20;
    }
    if (total_vram > 0 && total_vram <= (8704ull << 20)) return 192ull << 20;
    return 512ull << 20;
}

inline std::string session_refusal(int sessions, int64_t context, uint64_t need, uint64_t reserve, uint64_t free, uint64_t total_vram = 0) {
    const uint64_t margin = startup_margin_bytes(total_vram);
    const uint64_t total = need + reserve + margin;
    if (total <= free) return {};
    const auto mib = [](uint64_t n) { return std::to_string((n + (1ull << 20) - 1) >> 20); };
    return "qwen35: " + std::to_string(sessions) + " slot(s) at context " + std::to_string(context) +
           " need " + mib(need) + " MiB plus " + mib(reserve) + " MiB reserve and " + mib(margin) +
           " MiB startup margin (" + mib(total - free) + " MiB short). Free VRAM or lower --max-context" +
           (sessions > 1 ? " or --max-running" : "");
}

}  // namespace basalt::models::qwen35
