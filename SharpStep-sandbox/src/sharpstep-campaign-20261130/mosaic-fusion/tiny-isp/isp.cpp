#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

namespace {
constexpr int W=384,H=216,N=W*H,P=W+8,CW=W/2,CH=H/2,CP=CW+12;
inline int refl(int i,int n) {return i<0?-i:i>=n?2*n-2-i:i;}
inline uint8_t rgb8(float q4) {return std::clamp((int)std::lrintf(q4*(1.f/16)),0,255);}
struct Workspace {
    alignas(32) std::array<int16_t,N> raw;
    alignas(32) std::array<float,(H+8)*P> padded;
    alignas(32) std::array<float,N> filtered;
    alignas(32) std::array<int32_t,N> sums,squares;
    alignas(32) std::array<int16_t,(CH+4)*CP*4> cells;
    alignas(32) std::array<int16_t,CH*CW> luma;
    alignas(32) std::array<int16_t,4096> lut;
    Workspace() {for(int i=0;i<4096;++i)lut[i]=std::clamp((int)std::lrint((i-128)*1.0625),0,4080);}
    void decode(const uint8_t* src) {
        for(int i=0;i<N/2;++i){const int a=3*i;raw[2*i]=lut[(src[a]<<4)|(src[a+2]&15)];raw[2*i+1]=lut[(src[a+1]<<4)|(src[a+2]>>4)];}
    }
    template<class T> void pad(const T* in) {
        for(int y=-4;y<H+4;++y) {
            const T* row=in+refl(y,H)*W;float* p=padded.data()+(y+4)*P+4;
            for(int x=0;x<W;++x)p[x]=row[x];
            for(int j=1;j<=4;++j){p[-j]=row[j];p[W-1+j]=row[W-1-j];}
        }
    }
    void wiener(float dose) {
        for(int y=0;y<H;++y) for(int x=0;x<W;++x){
            int s=0,sq=0;const short* row=raw.data()+y*W;
            for(int i=-2;i<=2;++i){int u=row[(x&1)+2*refl((x>>1)+i,CW)];s+=u;sq+=u*u;}
            sums[y*W+x]=s;squares[y*W+x]=sq;
        }
        float scale=255.f/dose,read=9.f*scale*scale*256.f;
        for(int y=0;y<H;++y)for(int x=0;x<W;++x){
            int s=0,sq=0;
            for(int i=-2;i<=2;++i){int id=((y&1)+2*refl((y>>1)+i,CH))*W+x;s+=sums[id];sq+=squares[id];}
            float mean=s*(1.f/25),v=sq*(1.f/25)-mean*mean;
            float gain=1.f-std::min(1.f,(mean*16.f*scale+read)/std::max(.0001f,v));
            filtered[y*W+x]=mean+gain*(raw[y*W+x]-mean);
        }
    }
    template<bool bil> void demosaic(uint8_t* out) {
        for(int y=0;y<H;++y) for(int x=0;x<W;++x){
            const float* p=padded.data()+(y+4)*P+x+4;
            float v=*p,h1=p[-1]+p[1],v1=p[-P]+p[P],diag=p[-P-1]+p[-P+1]+p[P-1]+p[P+1];
            float green,other,hor,ver;
            if constexpr(bil){green=.25f*(h1+v1);other=.25f*diag;hor=.5f*h1;ver=.5f*v1;}
            else {
                float hf=p[-2]+p[2],vf=p[-2*P]+p[2*P];
                green=(4*v+2*(h1+v1)-(hf+vf))*.125f;
                other=(6*v+2*diag-1.5f*(hf+vf))*.125f;
                hor=(5*v+4*h1-diag-hf+.5f*vf)*.125f;
                ver=(5*v+4*v1-diag-vf+.5f*hf)*.125f;
            }
            uint8_t* o=out+3*(y*W+x);int c=(x&1)+(y&1);
            if(c==1){o[0]=rgb8((y&1)?ver:hor);o[1]=rgb8(v);o[2]=rgb8((y&1)?hor:ver);}
            else {o[c]=rgb8(v);o[1]=rgb8(green);o[2-c]=rgb8(other);}
        }
    }
    void prepare_cells() {
        for(int y=-2;y<CH+2;++y)for(int x=-2;x<CW+10;++x){
            int yy=std::clamp(y,0,CH-1),xx=std::clamp(x,0,CW-1);
            const short* r=raw.data()+2*yy*W+2*xx;
            short* p=cells.data()+4*((y+2)*CP+x+2);
            p[0]=r[0];p[1]=r[1];p[2]=r[W];p[3]=r[W+1];
            if(x==xx && y==yy)luma[y*CW+x]=(p[0]+p[1]+p[2]+p[3]+8)>>4;
        }
    }
    inline int bucket(int x,int y,bool edge) const {
        int i=y*CW+x;int b=luma[i]<256?0:(luma[i]<600?1:2);
        if(!edge)return b;
        int dx=luma[y*CW+std::min(x+1,CW-1)]-luma[y*CW+std::max(x-1,0)];
        int dy=luma[std::min(y+1,CH-1)*CW+x]-luma[std::max(y-1,0)*CW+x];
        int ax=std::abs(dx),ay=std::abs(dy);
        int orientation=ax+ay<84?0:(2*ay<ax?1:(2*ax<ay?2:(dx*dy>=0?3:4)));
        return 5*b+orientation;
    }
    template<int K> void regression(bool edge,const short* coeff,const int32_t* bias,uint8_t* out){
        constexpr int S=K==3?16:32,R=K/2;
        for(int y=0;y<CH;++y)for(int x=0;x<CW;++x){
            const int b=bucket(x,y,edge);
            const short* patch=cells.data()+4*((y+2-R)*CP+x+2-R);
            const short* weights=coeff+b*12*K*S;
            __m256i data[K][S/16];
            for(int i=0;i<K;++i)for(int u=0;u<S/16;++u)
                data[i][u]=_mm256_loadu_si256((const __m256i*)(patch+i*4*CP+u*16));
            for(int ch=0;ch<12;++ch){
                __m256i sum=_mm256_setzero_si256();
                for(int i=0;i<K;++i)for(int u=0;u<S/16;++u){
                    auto w=_mm256_loadu_si256((const __m256i*)(weights+(ch*K+i)*S+u*16));
                    sum=_mm256_add_epi32(sum,_mm256_madd_epi16(data[i][u],w));
                }
                __m128i s=_mm_add_epi32(_mm256_castsi256_si128(sum),_mm256_extracti128_si256(sum,1));
                s=_mm_hadd_epi32(s,s);s=_mm_hadd_epi32(s,s);
                int32_t val=_mm_cvtsi128_si32(s)+bias[12*b+ch];
                int pix=ch/3;out[(2*y+pix/2)*W*3+(2*x+pix%2)*3+ch%3]=std::clamp((val+8192)>>14,0,255);
            }
        }
    }
};
}
extern "C" void* create_isp(){return new Workspace;}
extern "C" void free_isp(void* p){delete static_cast<Workspace*>(p);}
extern "C" void convert(void* workspace,const uint8_t* src,int mode,float dose,const int16_t* weights,const int32_t* bias,uint8_t* out){
    Workspace& isp=*static_cast<Workspace*>(workspace);
    isp.decode(src);
    if(mode<=2){
        if(mode==2){isp.wiener(dose);isp.pad(isp.filtered.data());}else isp.pad(isp.raw.data());
        if(mode==0)isp.demosaic<true>(out);else isp.demosaic<false>(out);
    }else{
        isp.prepare_cells();
        if(mode<=4)isp.regression<3>(mode==4,weights,bias,out);
        else isp.regression<5>(mode==6,weights,bias,out);
    }
}
