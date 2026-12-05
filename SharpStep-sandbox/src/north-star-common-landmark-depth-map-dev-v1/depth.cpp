#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstddef>
constexpr int H=216, W=384, N=W*H;
struct Camera {
    const double *r,*p;
    double a,b,c;
    Camera(const double* rot,const double* pos):r(rot),p(pos) {
        a=-(p[0]*r[0]+p[1]*r[3]+p[2]*r[6]);
        b=-(p[0]*r[1]+p[1]*r[4]+p[2]*r[7]);
        c=-(p[0]*r[2]+p[1]*r[5]+p[2]*r[8]);
    }
    inline void project(double s,double u,double v,double &x,double &y,double &z) const {
        z=s*(r[0]+u*r[3]+v*r[6])+a;
        x=191.5-276.*(s*(r[1]+u*r[4]+v*r[7])+b)/z;
        y=107.5-276.*(s*(r[2]+u*r[5]+v*r[8])+c)/z;
    }
};
extern "C" void visibility(const float* depth,const uint8_t* id,const double* rot,const double* pos,const float* subdepth,const uint8_t* subid,uint8_t* ok) {
    Camera cam(rot,pos);
    for(int y=0;y<H;++y) for(int x=0;x<W;++x) {
        const int i=y*W+x;double sx,sy,sz;
        cam.project(depth[i],(191.5-x)/276.,(107.5-y)/276.,sx,sy,sz);
        int xx=static_cast<int>(std::nearbyint(sx)),yy=static_cast<int>(std::nearbyint(sy));
        ok[i]=sz>0. && xx>=0 && xx<W && yy>=0 && yy<H && subid[yy*W+xx]==id[i] && std::abs(subdepth[yy*W+xx]-sz)<=.035+.03*sz;
    }
}
extern "C" void maps(const float* depth,const double* rot,const double* pos,const uint8_t* masks,float* out0,float* out1) {
    for(int g=0;g<8;++g) {
        Camera c[6]={{rot+9*(g*6+0),pos+3*(g*6+0)},{rot+9*(g*6+1),pos+3*(g*6+1)},{rot+9*(g*6+2),pos+3*(g*6+2)},
                     {rot+9*(g*6+3),pos+3*(g*6+3)},{rot+9*(g*6+4),pos+3*(g*6+4)},{rot+9*(g*6+5),pos+3*(g*6+5)}};
        for(int y=0;y<H;++y) for(int x=0;x<W;++x) {
            const int i=y*W+x; const double d=depth[i],u=(191.5-x)/276.,v=(107.5-y)/276.;
            double ax=0.,ay=0.,bx=0.,by=0.;
            for(int j=0;j<6;++j){
                double sx,sy,sz;c[j].project(d,u,v,sx,sy,sz);sx-=x;sy-=y;ax+=sx;ay+=sy;
                if(masks[(6*g+j)*N+i]){bx+=sx;by+=sy;}
            }
            const int k=2*(g*N+i);
            out0[k]=x-static_cast<float>(ax/6.);out0[k+1]=y-static_cast<float>(ay/6.);
            out1[k]=x-static_cast<float>(bx/6.);out1[k+1]=y-static_cast<float>(by/6.);
        }
    }
}
