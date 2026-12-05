#include <cmath>
#include <algorithm>
#include <cstdint>
extern "C" void sample(int w,int h,const double* inv,const uint8_t* tex,int tw,int th,uint8_t* out,uint8_t* mask){
    for(int y=0;y<h;++y)for(int x=0;x<w;++x){
        const double scale=inv[6]*x+inv[7]*y+inv[8];
        const double u=(inv[0]*x+inv[1]*y+inv[2])/scale;
        const double v=(inv[3]*x+inv[4]*y+inv[5])/scale;
        const int idx=y*w+x;
        const bool hit=scale>0. && std::abs(u)<=.12 && std::abs(v)<=.08;
        mask[idx]=hit;out[idx]=127;
        if(!hit)continue;
        const double tx=(u/.24+.5)*(tw-1),ty=(.5-v/.16)*(th-1);
        const int x0=std::clamp((int)std::floor(tx),0,tw-1),y0=std::clamp((int)std::floor(ty),0,th-1);
        const int x1=std::min(x0+1,tw-1),y1=std::min(y0+1,th-1);
        const double fx=tx-x0,fy=ty-y0;
        const double a=tex[y0*tw+x0]+fx*(tex[y0*tw+x1]-tex[y0*tw+x0]);
        const double b=tex[y1*tw+x0]+fx*(tex[y1*tw+x1]-tex[y1*tw+x0]);
        const float linear=static_cast<float>((a+fy*(b-a))/255.);
        out[idx]=static_cast<uint8_t>(std::nearbyint(double(linear)*255.));
    }
}
