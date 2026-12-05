#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

constexpr int W=384, H=216, N=W*H;
static inline int color(int x,int y){return (x&1)+(y&1);}
static inline uint8_t u8(float x){return static_cast<uint8_t>(std::clamp(std::nearbyint(x),0.f,255.f));}

// The same quantized, BORDER_REPLICATE RGGB remap as OpenCV, with its three
// coverage channels and independent confidence stored next to warped RGB.
extern "C" void seven(const int16_t* xy,const uint16_t* frac,const float* conf,
                      const uint8_t* warped,uint8_t* out){
 for(int i=0;i<N;++i){
  const int x=xy[2*i],y=xy[2*i+1],fx=frac[i]&31,fy=frac[i]>>5;
  int xx[2]={std::clamp(x,0,W-1),std::clamp(x+1,0,W-1)};
  int yy[2]={std::clamp(y,0,H-1),std::clamp(y+1,0,H-1)};
  int sums[3]={};const int wx[2]={32-fx,fx},wy[2]={32-fy,fy};
  for(int j=0;j<2;++j)for(int k=0;k<2;++k)sums[color(xx[k],yy[j])]+=wx[k]*wy[j];
  for(int c=0;c<3;++c)out[7*i+c]=u8(sums[c]*(255.f/1024.f));
  out[7*i+3]=u8(conf[i]*255.f);
  std::memcpy(out+7*i+4,warped+3*i,3);
 }
}
// Exact frozen pixel_unshuffle channel order; only materialize the channels used by the head.
extern "C" void pack(const uint8_t* base,const uint8_t* raw,const uint8_t* mhc,
 const uint8_t* past0,const uint8_t* past1,const uint8_t* past2,
 const float* lut,int nchan,float* packed){
 const uint8_t* hist[3]={past0,past1,past2};
 for(int y=0;y<H/2;++y)for(int x=0;x<W/2;++x){
  float* target=packed+(y*(W/2)+x)*nchan*4;
  for(int sy=0;sy<2;++sy)for(int sx=0;sx<2;++sx){
   int i=(2*y+sy)*W+2*x+sx,p=2*sy+sx;
   for(int c=0;c<3;++c){target[4*c+p]=lut[base[3*i+c]];target[4*(c+4)+p]=lut[mhc[3*i+c]];}
   target[12+p]=lut[raw[i]];
   if(nchan==28)for(int j=0;j<3;++j)for(int k=0;k<7;++k){
    const int c=k<4?7+4*j+k:19+3*j+k-4;
    target[4*c+p]=hist[j]?lut[hist[j][7*i+k]]:lut[0];
   }
  }
 }
}
extern "C" void emit(const uint8_t* base,const float* delta,uint8_t* out){
 for(int y=0;y<H;++y)for(int x=0;x<W;++x){
  const int i=y*W+x,p=(y&1)*2+(x&1),j=(y/2)*(W/2)+x/2;
  for(int k=0;k<3;++k)out[3*i+k]=u8((base[3*i+k]/255.f+delta[12*j+4*k+p])*255.f);
 }
}

// Compute both warped photos, the mask coverage and the backward vector using
// one set of native quantized coordinates. U8 bilinear uses OpenCV's half-up rounding.
extern "C" void fused_field(const int16_t* xy,const uint16_t* frac,const uint8_t* direct,
 const uint8_t* guide,const uint8_t* current,const float* backward,const float* forward,
 float* out_diff,float* fb2,uint8_t* seven) {
 for(int i=0;i<N;++i){
  const int x=xy[2*i],y=xy[2*i+1],fx=frac[i]&31,fy=frac[i]>>5;
  const int x0=std::clamp(x,0,W-1),x1=std::clamp(x+1,0,W-1);
  const int y0=std::clamp(y,0,H-1),y1=std::clamp(y+1,0,H-1);
  const int ids[4]={y0*W+x0,y0*W+x1,y1*W+x0,y1*W+x1};
  const int ws[4]={(32-fx)*(32-fy),fx*(32-fy),(32-fx)*fy,fx*fy};
  int a=((x0&1)?0:32-fx)+((x1&1)?0:fx),b=((y0&1)?0:32-fy)+((y1&1)?0:fy);
  int red=a*b,blue=(32-a)*(32-b);
  seven[i*7]=u8(red*255.f/1024.f);seven[i*7+1]=u8((1024-red-blue)*255.f/1024.f);seven[i*7+2]=u8(blue*255.f/1024.f);
  int diff=0;
  for(int c=0;c<3;++c){
   int g=0,d=0;
   for(int k=0;k<4;++k){d+=ws[k]*direct[ids[k]*3+c];g+=ws[k]*guide[ids[k]*3+c];}
   seven[i*7+4+c]=(d+512)>>10;diff+=std::abs(int(current[3*i+c])-((g+512)>>10));
  }
  out_diff[i]=diff/3.f;
  float bx=0,by=0;
  for(int k=0;k<4;++k){const float w=ws[k]/1024.f;bx+=w*backward[ids[k]*2];by+=w*backward[ids[k]*2+1];}
  float xx=forward[2*i],yy=forward[2*i+1],dx=xx+bx-i%W,dy=yy+by-i/W;
  fb2[i]=(xx>=0&&xx<=W-1&&yy>=0&&yy<=H-1)?(dx*dx+dy*dy)/2.25f:-1.f;
 }
}
extern "C" void finish_field(const float* diff,const float* fb2,const float* inv,uint8_t* seven){
 for(int i=0;i<N;++i){const float d=diff[i]*inv[i];
  seven[7*i+3]=fb2[i]<0?0:u8(255.f*std::exp(-.5f*(d*d+fb2[i])));}
}
