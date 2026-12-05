// Ray-cast a fixed pinhole camera against a textured room and three opaque cuboids.
// World-to-scene registration is performed in the Python caller. The unnormalised
// ray has forward FLU component 1, so its nearest positive parameter is optical Z.
#include <algorithm>
#include <cmath>
#include <cstdint>

extern "C" void scene_image(int height, int width, const double* intrinsics,
                            const double* pos, const double* rot, const double* bounds,
                            const double* boxes, const unsigned char* texture, int tile,
                            float* rgb, float* depth, unsigned char* ids) {
    constexpr int nbox = 3;
    const double fx = intrinsics[0], fy = intrinsics[1];
    const double cx = intrinsics[2], cy = intrinsics[3];
    for (int y = 0; y < height; ++y) {
        const double up = (cy-y)/fy;
        for (int x = 0; x < width; ++x) {
            const double left = (cx-x)/fx;
            double ray[3], inv[3];
            for (int k = 0; k < 3; ++k) {
                ray[k] = rot[3*k] + left*rot[3*k+1] + up*rot[3*k+2];
                inv[k] = 1.0/(std::abs(ray[k]) < 1e-14 ? std::copysign(1e-14, ray[k]) : ray[k]);
            }
            int axis = 0;
            double best = 1e20;
            for (int k = 0; k < 3; ++k) {
                const double d = (bounds[(ray[k]>0 ? 3 : 0)+k]-pos[k])*inv[k];
                if (d < best) { best = d; axis = k; }
            }
            int id = axis==2 && ray[2]<0 ? 1 : (axis==0 && ray[0]>0 ? 2 : 6);
            for (int b = 0; b < nbox; ++b) {
                double near = -1e20, far = best;
                int face = 0;
                const double* box = boxes + b*6;
                for (int k = 0; k < 3; ++k) {
                    double a = (box[k]-pos[k])*inv[k], e = (box[3+k]-pos[k])*inv[k];
                    if (a>e) std::swap(a,e);
                    if (a>near) { near=a; face=k; }
                    far = std::min(far, e);
                }
                if (near>0 && near<=far && near<best) {
                    best=near; axis=face; id=b+3;
                }
            }
            double hit[3];
            for(int k=0;k<3;++k) hit[k]=pos[k]+best*ray[k];
            const int horiz=axis==0?1:0, vert=axis==2?1:2;
            double u,v;
            if(id>=3 && id<=5) {
                const double* box=boxes+(id-3)*6;
                u=(box[horiz+3]-hit[horiz])/(box[horiz+3]-box[horiz]);
                v=(box[vert+3]-hit[vert])/(box[vert+3]-box[vert]);
                u=std::clamp(u,0.,1.)*(tile-1); v=std::clamp(v,0.,1.)*(tile-1);
            } else {
                const double repeat = id==1 ? 0.65 : 1.30;
                u = -hit[horiz]*tile/repeat; v=-hit[vert]*tile/repeat;
            }
            int ix=static_cast<int>(std::floor(u)), iy=static_cast<int>(std::floor(v));
            const float dx=static_cast<float>(u-ix), dy=static_cast<float>(v-iy);
            const int mask=tile-1, n=(y*width+x);
            const auto *atlas=texture+(id-1)*tile*tile*3;
            const auto *p00=atlas+(((iy&mask)*tile+(ix&mask))*3);
            const auto *p10=atlas+(((iy&mask)*tile+((ix+1)&mask))*3);
            const auto *p01=atlas+((((iy+1)&mask)*tile+(ix&mask))*3);
            const auto *p11=atlas+((((iy+1)&mask)*tile+((ix+1)&mask))*3);
            const float shade=(id>=3 && id<=5) ? (axis==0 ? 1.f : (axis==1 ? 0.77f : 1.04f)) : 1.f;
            for(int ch=0;ch<3;++ch) {
                const float top=p00[ch]+dx*(p10[ch]-p00[ch]);
                const float bottom=p01[ch]+dx*(p11[ch]-p01[ch]);
                rgb[n*3+ch]=std::clamp((top+dy*(bottom-top))*(shade/255.f),0.f,1.f);
            }
            depth[n]=static_cast<float>(best);
            ids[n]=static_cast<unsigned char>(id);
        }
    }
}
