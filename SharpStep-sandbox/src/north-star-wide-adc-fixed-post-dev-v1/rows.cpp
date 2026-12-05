#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

// All arithmetic in the final expression is a separately rounded float32 operation.
static inline uint8_t wiener(float x, float mean, float second, float shot, float read) {
    float variance = std::max(second - mean * mean, 0.f);
    float noise = mean * shot + read;
    float weight = 1.f - std::min(1.f, noise / std::max(variance, .0001f));
    float result = mean + weight * (x - mean);
    return (uint8_t)std::nearbyint(std::min(255.f, std::max(0.f, result)));
}

extern "C" void finish(const uint8_t* __restrict pixels, const float* __restrict mean,
                       const float* __restrict second, float shot, float read,
                       uint8_t* __restrict result, int n) {
    for (int i = 0; i < n; ++i)
        result[i] = wiener(pixels[i], mean[i], second[i], shot, read);
}

static int reflect101(int i, int n) {
    if (i < 0) return -i;
    if (i >= n) return 2 * n - 2 - i;
    return i;
}

// Per-column five-row integer sums. Every update is exact for uint8 input.
extern "C" void rows(const uint8_t* __restrict pixels, float shot, float read,
                        uint8_t* __restrict output, int height, int width, int exact_scale, int lo, int hi) {
    const int stride = width * 3;
    std::vector<int> sum(stride + 12), squared(stride + 12);
    int* v = sum.data() + 6;
    int* q = squared.data() + 6;
    for (int k = -2; k <= 2; ++k) {
        const uint8_t* row = pixels + reflect101(lo+k, height) * stride;
        for (int x = 0; x < stride; ++x) {
            v[x] += row[x];
            q[x] += row[x] * row[x];
        }
    }
    for (int y = lo; y < hi; ++y) {
        for (int k = 0; k < 6; ++k) {
            int left = k < 3 ? k+6 : k;
            int right = k < 3 ? stride-6+k : stride-12+k;
            v[k-6] = v[left];
            q[k-6] = q[left];
            v[stride+k] = v[right];
            q[stride+k] = q[right];
        }
        for (int x = 0; x < stride; ++x) {
            int a = v[x-6] + v[x-3] + v[x]+v[x+3]+v[x+6];
            float mean = exact_scale ? float(a * .04) : (a * .04f);
            int b = q[x-6] + q[x-3] + q[x]+q[x+3]+q[x+6];
            float second = exact_scale ? float(b * .04) : (b * .04f);
            output[y*stride+x] = wiener(pixels[y*stride+x], mean, second, shot, read);
        }
        if (y+1 < hi) {
            const uint8_t* plus = pixels + reflect101(y + 3, height) * stride;
            const uint8_t* minus = pixels + reflect101(y - 2, height) * stride;
            for (int x = 0; x < stride; ++x) {
                v[x] += plus[x] - minus[x];
                q[x] += plus[x] * plus[x] - minus[x] * minus[x];
            }
        }
    }
}
