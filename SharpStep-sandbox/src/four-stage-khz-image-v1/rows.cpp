#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
extern "C" void scene_image(int,int,const double*,const double*,const double*,const double*,const double*,const unsigned char*,int,float*,float*,unsigned char*);
extern "C" void rolling(int h, int w, int samples, const double* lens, const double* pos, const double* rot,
                        const double* bounds,const double* boxes, const unsigned char* texture,int tile,float* rgb) {
    std::vector<float> radiance(3*w),depth(w);
    std::vector<unsigned char> ids(w);
    std::vector<double> sums(3*w);
    for(int y=0;y<h;y++) {
        std::array<double,4> intr={lens[0],lens[1],lens[2],lens[3]-y};
        std::fill(sums.begin(),sums.end(),0.);
        for(int j=0;j<samples;j++) {
            int p=y*samples+j;
            scene_image(1,w,intr.data(),pos+p*3,rot+p*9,bounds,boxes,texture,tile,radiance.data(),depth.data(),ids.data());
            for(int x=0;x<3*w;x++) sums[x]+=radiance[x];
        }
        for(int x=0;x<3*w;x++) rgb[(y*w*3)+x]=float(sums[x]/samples);
    }
}
