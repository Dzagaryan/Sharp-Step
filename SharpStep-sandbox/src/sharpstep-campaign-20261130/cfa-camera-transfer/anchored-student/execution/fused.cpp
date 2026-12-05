#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
namespace {
constexpr int W=384,H=216,D=31;
struct Tables { std::array<float,256> level{}; Tables(){for(int i=0;i<256;++i) level[i]=i/255.f;} };
const Tables table;
inline int ix(int y,int x){return y*W+x;}
}
extern "C" void transform(const uint8_t* base,const uint8_t* aligned,const uint8_t* gray,
                          const uint8_t* delta,const float* coords,float dose,bool history,
                          const uint16_t* raw,float c0,float c1,uint8_t* next,float* features) {
    const float noise=5.f*std::pow(255.f/dose,2.f);
    for(int y=0;y<H;y+=2)for(int x=0;x<W;x+=2){
        float* v=features+(y/2*(W/2)+x/2)*D;
        float confs[4];
        for(int p=0;p<4;++p){
            int i=ix(y+p/2,x+p%2),site=(p==0?0:p==3?2:1);
            float conf=0;
            if(history){
                const float var=(20.f+140.f*float(gray[i])/dose)+noise;
                const float d=delta[i],cx=coords[2*i],cy=coords[2*i+1];
                if(cx>=0 && cx<=W-1 && cy>=0 && cy<=H-1) conf=.72f*var/(var+d*d);
            }
            confs[p]=conf;
            for(int c=0;c<3;++c){
                int j=3*i+c,ch=c*4+p;
                uint8_t old=base[j];
                uint8_t mixed=history?std::clamp(int(std::nearbyint(float(old)+conf*(float(aligned[j])-float(old)))),0,255):old;
                next[j]=mixed;
                v[ch]=2.f*table.level[old]-1.f;
                v[16+ch]=4.f*(table.level[mixed]-table.level[old]);
                if(c==site)v[12+p]=4.f*((float(raw[i])-128.f)/3840.f-table.level[old]);
            }
        }
        v[28]=.25f*((confs[0]+confs[1])+(confs[2]+confs[3]));
        v[29]=c0;v[30]=c1;
    }
}
extern "C" void finish(const uint8_t* base,const float* change,uint8_t* out){
    for(int hy=0;hy<H/2;++hy)for(int hx=0;hx<W/2;++hx){
        const float* v=change+12*(hy*W/2+hx);
        for(int p=0;p<4;++p)for(int c=0;c<3;++c){
            int j=3*ix(hy*2+p/2,hx*2+p%2)+c;
            float q=table.level[base[j]]+.20f*v[c*4+p];
            out[j]=std::clamp(int(std::nearbyint(q*255.f)),0,255);
        }
    }
}
