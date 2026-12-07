#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
// Two-pass bilinear forward splat with depth ordering and an explicit coverage plane.
extern "C" void paint_forward(int h,int w,const float* uv,const float* z,const unsigned char* input,unsigned char* out,unsigned char* covered){
    int n=h*w;
    std::vector<float> front(n,1e15f), weight(n,0), color(3*n,0);
    for(int pass=0; pass<2; ++pass){
        for(int p=0;p<n;++p){
            float x=uv[2*p],y=uv[2*p+1],d=z[p];
            if(!(x>=-1 && x<w && y>=-1 && y<h && d>0))continue;
            int ix=int(std::floor(x)),iy=int(std::floor(y));
            for(int j=0;j<2;++j)for(int i=0;i<2;++i){
                int xx=ix+i,yy=iy+j;if(xx<0||xx>=w||yy<0||yy>=h)continue;
                int q=yy*w+xx;
                float a=(1-std::abs(xx-x))*(1-std::abs(yy-y));if(a<=1.e-6f)continue;
                if(pass==0){front[q]=std::min(front[q],d);continue;}
                if(d>front[q]+.025f+.025f*d)continue;
                weight[q]+=a; for(int k=0;k<3;++k)color[3*q+k]+=a*input[3*p+k];
            }
        }
    }
    for(int p=0;p<n;++p){covered[p]=(weight[p]>0);for(int k=0;k<3;++k)
        out[3*p+k]=covered[p]?std::clamp(int(std::lround(color[3*p+k]/weight[p])),0,255):0;}
}
