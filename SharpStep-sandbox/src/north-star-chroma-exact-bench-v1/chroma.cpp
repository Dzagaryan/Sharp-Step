#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
inline int gray(int r, int g, int b) {
    return (9798*r + 19235*g + 3735*b + 16384) >> 15;
}
inline int clamp(int x) {
    return std::max(0, std::min(255, x));
}
inline int rounded(float x) {
    return clamp(static_cast<int>(std::lrintf(x)));
}
}

extern "C" void integer_gray(const std::uint8_t* __restrict color,
                             std::uint8_t* __restrict output, int pixels) {
    for (int i=0; i<pixels; ++i) {
        output[i] = gray(color[3*i],color[3*i+1],color[3*i+2]);
    }
}

extern "C" void recolor(const std::uint8_t* __restrict color,
                        const std::uint8_t* __restrict target,
                        const float* __restrict source_luma,
                        std::uint8_t* __restrict output, int pixels) {
    for (int i=0; i<pixels; ++i) {
        const auto* in = color+3*i;
        const float source = source_luma[i];
        const float y = target[i];
        const float cr = in[0]-source;
        const float cg = in[1]-source;
        const float cb = in[2]-source;
        const float max_chroma = std::max(cr,std::max(cg,cb));
        const float min_chroma = -std::min(cr,std::min(cg,cb));
        const float headroom = 255.f-y;
        float scale=1.f;
        if (max_chroma>headroom || min_chroma>y || y==0.f || headroom==0.f) {
            scale=std::min(1.f,std::min(headroom/std::max(.000001f,max_chroma),
                                       y/std::max(.000001f,min_chroma)));
        }
        int r=rounded(y+scale*cr), g=rounded(y+scale*cg), b=rounded(y+scale*cb);
        int delta=target[i]-gray(r,g,b);
        if (delta!=0) {
            r=clamp(r+delta);g=clamp(g+delta);b=clamp(b+delta);
            delta=target[i]-gray(r,g,b);
            if (delta!=0) {
                g=clamp(g+2*delta);
                if (gray(r,g,b)!=target[i]) r=g=b=target[i];
            }
        }
        auto* out=output+3*i;
        out[0]=r;out[1]=g;out[2]=b;
    }
}
