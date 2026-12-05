#include <algorithm>
#include <cmath>
#include <cstdint>

extern "C" int tone(const uint16_t* counts, uint8_t* rgb, int pixels, double target) {
    uint32_t hist[16384] = {};
    for (int i = 0; i < pixels; ++i) {
        ++hist[counts[3 * i + 1]];
    }
    const double rank = 0.90 * (pixels - 1);
    const int lower = static_cast<int>(rank);
    int left = 0, right = 0, prefix = 0;
    for (int k = 0; k < 16384; ++k) {
        prefix += hist[k];
        if (prefix <= lower) left = k + 1;
        if (prefix > lower + 1) { right = k; break; }
    }
    const double quantile = left + (rank - lower) * (right - left);
    const int white = std::clamp(static_cast<int>(std::nearbyint(255 * quantile / target)), 32, 16383);
    uint8_t table[16384];
    for (int value = 0; value < white; ++value) {
        table[value] = static_cast<uint8_t>(std::nearbyint((255.0 * value) / white));
    }
    std::fill(table + white, table + 16384, uint8_t(255));
    for (int i = 0; i < pixels * 3; ++i) rgb[i] = table[counts[i]];
    return white;
}
