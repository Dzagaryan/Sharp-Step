#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

extern "C" void columns(const uint8_t*, float, float, uint8_t*, int, int, int);

// The interior of each overlapping strip has exactly the original 5x5 neighbourhood.
extern "C" void full_bands(const uint8_t* raw, uint8_t* out, float shot, float read,
                           int height, int width, int workers) {
    const int stride = width * 3;
    #pragma omp parallel for num_threads(workers) schedule(static, 1)
    for (int strip = 0; strip < workers; ++strip) {
        int first = strip * height / workers;
        int end = (strip + 1) * height / workers;
        int begin_halo = std::max(0, first - 2);
        int end_halo = std::min(height, end + 2);
        std::vector<uint8_t> buffer((end_halo - begin_halo) * stride);
        columns(raw + begin_halo * stride, shot, read, buffer.data(),
                end_halo - begin_halo, width, 1);
        std::memcpy(out + first * stride, buffer.data() + (first - begin_halo) * stride,
                    (end - first) * stride);
    }
}
