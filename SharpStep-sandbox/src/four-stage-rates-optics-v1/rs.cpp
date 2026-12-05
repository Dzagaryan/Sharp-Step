#include <algorithm>
#include <vector>
extern "C" void scene_image(int,int,const double*,const double*,const double*,const double*,const double*,const unsigned char*,int,float*,float*,unsigned char*);
extern "C" void integrate_rows(int n,int h,int w,const double* lens,const double* loc,const double* rot,const double* bounds,const double* boxes,const unsigned char* atlas,int tile,float* img) {
    std::vector<float> rgb(3*w),depth(w);
    std::vector<unsigned char> ids(w);
    std::fill(img,img+3*w*h,0.f);
    for(int s=0;s<n;++s) for(int y=0;y<h;++y){
        const double intrinsics[]={lens[0],lens[1],lens[2],lens[3]-y};
        const int idx=s*h+y;
        scene_image(1,w,intrinsics,loc+3*idx,rot+9*idx,bounds,boxes,atlas,tile,rgb.data(),depth.data(),ids.data());
        float* dest=img+3*w*y;
        for(int j=0;j<3*w;++j)dest[j]+=rgb[j]/n;
    }
}
