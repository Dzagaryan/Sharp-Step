#include <cstdint>
#include <algorithm>
#include <cstring>
#include <vector>
#include <omp.h>
#include <sched.h>

extern "C" void columns(const uint8_t*, float, float, uint8_t*, int, int, int);

// Pin the four filter tasks, keeping the physics main thread on its own cores.
extern "C" int camera_bands(const uint8_t* raw, uint8_t* out, float shot, float read) {
    constexpr int height = 216, stride = 384 * 3, workers = 4;
    constexpr int cores[] = {10, 0, 2, 4};
    int failed = 0;
    #pragma omp parallel num_threads(workers) reduction(+:failed)
    {
        const int strip = omp_get_thread_num();
        if (omp_get_num_threads() != workers) ++failed;
        cpu_set_t prev, local;
        if (sched_getaffinity(0, sizeof(prev), &prev) != 0) ++failed;
        CPU_ZERO(&local);
        CPU_SET(cores[strip], &local);
        if (sched_setaffinity(0, sizeof(local), &local) != 0) ++failed;
        const int first = height * strip / workers, end = height * (strip+1) / workers;
        const int lo = std::max(0,first-2), hi = std::min(height,end+2);
        std::vector<uint8_t> buf((hi-lo)*stride);
        columns(raw+lo*stride,shot,read,buf.data(),hi-lo,384,1);
        std::memcpy(out+first*stride,buf.data()+(first-lo)*stride,(end-first)*stride);
        if (sched_setaffinity(0, sizeof(prev), &prev) != 0) ++failed;
    }
    return failed;
}
