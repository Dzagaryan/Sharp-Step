#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
constexpr int W=384, H=216, N=W*H;
inline int channel(int x,int y) {return (x & 1)+(y & 1);}
struct Sites {int index[4], color[4]; float wt[4];};
inline Sites sites(const short* xy, unsigned short fraction) {
    const int x=xy[0], y=xy[1], a=fraction%32, b=fraction/32;
    const int x0=std::clamp(x,0,W-1), x1=std::clamp(x+1,0,W-1);
    const int y0=std::clamp(y,0,H-1), y1=std::clamp(y+1,0,H-1);
    return {{y0*W+x0,y0*W+x1,y1*W+x0,y1*W+x1},
            {channel(x0,y0),channel(x1,y0),channel(x0,y1),channel(x1,y1)},
            {(32-a)*(32-b)/1024.f,a*(32-b)/1024.f,(32-a)*b/1024.f,a*b/1024.f}};
}
}

extern "C" void rotations(const double* m, float* out) {
    for(int y=0;y<H;++y) for(int x=0;x<W;++x) {
        double a=(191.5-x)/276., b=(107.5-y)/276.;
        double z=m[0]+m[1]*a+m[2]*b;
        out[2*(y*W+x)]=(191.5*z-276.*(m[3]+m[4]*a+m[5]*b))/z;
        out[2*(y*W+x)+1]=(107.5*z-276.*(m[6]+m[7]*a+m[8]*b))/z;
    }
}
extern "C" void guide_diff(const uint8_t* a,const uint8_t* b,float* diff){
    for(int i=0;i<N;++i) {
        int d=std::abs(a[3*i]-b[3*i])+std::abs(a[3*i+1]-b[3*i+1])+std::abs(a[3*i+2]-b[3*i+2]);
        diff[i]=d/3.f;
    }
}
extern "C" void tolerance(const uint8_t* rgb, double dose,float* inv) {
    for(int i=0;i<N;++i) {
        double mean=(rgb[i*3]+rgb[i*3+1]+rgb[i*3+2])/765.;
        inv[i]=1./(4.+1.5*255.*std::sqrt(mean/dose+9./(dose*dose)));
    }
}
extern "C" void residual(const uint8_t* base,const uint8_t* raw,const short* xy,const unsigned short* fraction,float* delta) {
    for(int y=0;y<H;++y) for(int x=0;x<W;++x) {
        int i=y*W+x, c=channel(x,y); Sites s=sites(xy+2*i,fraction[i]);
        float p=0; for(int j=0;j<4;++j)p+=base[3*s.index[j]+c]*s.wt[j];
        delta[i]=raw[i]-p;
    }
}
extern "C" void confidence(const float* forward,const float* reverse_shift,const float* diff,const float* inv,float* conf) {
    for(int y=0;y<H;++y) for(int x=0;x<W;++x){
        int i=y*W+x;const float xx=forward[2*i],yy=forward[2*i+1];conf[i]=0;
        if(xx>=0 && xx<=W-1 && yy>=0 && yy<=H-1) {
            const float dx=xx+reverse_shift[2*i]-x, dy=yy+reverse_shift[2*i+1]-y;
            const float scaled=diff[i]*inv[i];
            conf[i]=std::exp(-.5f*(scaled*scaled+(dx*dx+dy*dy)/2.25f));
        }
    }
}
extern "C" void rotation_confidence(const float* forward,const float* diff,const float* inv,float* conf) {
    for(int i=0;i<N;++i){
        float x=forward[2*i],y=forward[2*i+1],v=diff[i]*inv[i];
        conf[i]=(x>=0 && x<=W-1 && y>=0 && y<=H-1)?std::exp(-.5f*v*v):0;
    }
}
extern "C" void weights(const float* delta,const short* xy,const unsigned short* fraction,const float* conf,float* out) {
    for(int i=0;i<N;++i){
        Sites s=sites(xy+2*i,fraction[i]);float* v=out+6*i;
        std::fill(v,v+6,0.f);
        for(int j=0;j<4;++j){int c=s.color[j];v[c]+=s.wt[j]*delta[s.index[j]];v[c+3]+=s.wt[j];}
        for(int j=0;j<6;++j)v[j]*=conf[i];
    }
}
extern "C" void finish(const uint8_t* base,const uint8_t* raw,const float* a,const float* b,const float* c,
                       int n,float alpha,int current,uint8_t* output){
    for(int y=0;y<H;++y)for(int x=0;x<W;++x){int i=y*W+x;
        for(int k=0;k<3;++k){const int j=i*6+k;float numerator=0,den=0;
            if(n>=1){numerator+=a[j];den+=a[j+3];}if(n>=2){numerator+=b[j];den+=b[j+3];}if(n>=3){numerator+=c[j];den+=c[j+3];}
            if(current && k==channel(x,y)){numerator+=raw[i]-base[3*i+k];den+=1;}
            int v=std::lrintf(base[i*3+k]+alpha*(numerator/(den+.75f)));output[i*3+k]=std::clamp(v,0,255);}
    }
}
