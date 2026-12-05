// Fixed-depth, single-frame FP32 version of MotionFields' four row iterations and two exposure boundaries.
#include <algorithm>
#include <cmath>

namespace {
struct XY { float x, y; };
struct XYZ { float x, y, z; };

inline XYZ cross(XYZ a, XYZ b) {
    return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x};
}
inline float sinc(float x) { return x == 0.f ? 1.f : std::sin(x) / x; }
inline float row_time(float y, int height, float scan) {
    return (std::clamp(y, 0.f, static_cast<float>(height-1)) / (height-1) - .5f) * scan;
}

inline XY project(const float* pose, int banks, float time, float span, XYZ point,
                  XY center, float focal) {
    float band = std::clamp((time/span + .5f)*(banks-1), 0.f, static_cast<float>(banks-1));
    int lower = std::min(static_cast<int>(band), banks-2);
    const float* start = pose + lower*6;
    float w = band - lower;
    float p[6];
    for (int k=0;k<6;++k) p[k] = start[k] + w*(start[k+6]-start[k]);
    XYZ offset {point.x-p[0], point.y-p[1], point.z-p[2]};
    XYZ axis {p[3],p[4],p[5]};
    float squared = axis.x*axis.x + axis.y*axis.y + axis.z*axis.z;
    XYZ first = cross(axis,offset), second = cross(axis, first);
    float a, h;
    if (squared < .015625f) { // |angle| < 1/8 rad. First omitted sinc term < 7.6e-10.
        a = 1.f + squared*(-1.f/6.f + squared/120.f);
        float quarter = .25f*squared;
        h = 1.f + quarter*(-1.f/6.f + quarter/120.f);
    } else {
        float angle = std::sqrt(squared);
        a = sinc(angle);
        h = sinc(.5f*angle);
    }
    float b = .5f*h*h;
    float front = std::max(.1f, offset.x-a*first.x+b*second.x);
    return {center.x-focal*(offset.y-a*first.y+b*second.y)/front,
            center.y-focal*(offset.z-a*first.z+b*second.z)/front};
}
}

extern "C" void sharpstep_grid(const float* pose, int banks, int height, int width, float depth,
                               float focal, float span, float scan, float exposure, int threads,
                               float* grid, float* fields) {
    const int plane = height*width;
    XY center { .5f*(width-1), .5f*(height-1) };
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int y=0;y<height;++y) {
        for (int x=0;x<width;++x) {
            XYZ point {depth, depth*((center.x-x)/focal), depth*((center.y-y)/focal)};
            XY source {static_cast<float>(x), static_cast<float>(y)};
            for (int i=0;i<4;++i) {
                source = project(pose,banks,row_time(source.y,height,scan),span,point,center,focal);
            }
            float middle = row_time(source.y,height,scan);
            XY early = project(pose,banks,middle-.5f*exposure,span,point,center,focal);
            XY late = project(pose,banks,middle+.5f*exposure,span,point,center,focal);
            int i = y*width+x;
            grid[2*i] = source.x/center.x-1;
            grid[2*i+1] = source.y/center.y-1;
            fields[i] = source.x-x;
            fields[plane+i] = source.y-y;
            fields[2*plane+i] = late.x-early.x;
            fields[3*plane+i] = late.y-early.y;
        }
    }
}
