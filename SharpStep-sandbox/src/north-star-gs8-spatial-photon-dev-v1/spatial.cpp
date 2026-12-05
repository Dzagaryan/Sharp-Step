#include <algorithm>
#include <cmath>
#include <cstdint>
// Features and production output share exactly the same border and direction rules.
// Ties resolve horizontal, vertical, NW-SE, then NE-SW. All inputs are 384x216 RGB.
extern "C" void spatial(const uint8_t* raw,const uint8_t* p,const uint8_t* gray,
 const uint8_t* box,const uint8_t* photo_box,int light,const double* coef,
 double strength,uint8_t* out,float* samples,int32_t* bins,int H,int W) {
    const int dx[]={1,0,1,1},dy[]={0,1,1,-1};
    int n=0;
    for(int y=0;y<H;y++)for(int x=0;x<W;x++){
        if(samples && (x%8!=4 || y%8!=4))continue;
        int i=y*W+x,last=gray[i],lo=last,hi=last,edge=10000,chosen[4]={i,i,i,i};
        for(int d=0;d<4;d++){
            int idx[4],cost=0;
            for(int k=0;k<4;k++){
                int step=k<2?k-2:k-1;
                int xx=std::clamp(x+step*dx[d],0,W-1),yy=std::clamp(y+step*dy[d],0,H-1);
                idx[k]=yy*W+xx;
                int v=gray[idx[k]];cost+=std::abs(v-last);
                if(std::abs(step)==1){lo=std::min(lo,v);hi=std::max(hi,v);}
            }
            if(cost<edge){edge=cost;std::copy(idx,idx+4,chosen);}
        }
        int bin=light*3+(hi-lo<4?0:hi-lo<16?1:2);
        for(int c=0;c<3;c++){
            int j=i*3+c;double dir=0.;
            for(int k:chosen)dir+=raw[k*3+c]*.25;
            double f[4]={double(raw[j])-p[j],dir-p[j],double(box[j])-p[j],double(p[j])-photo_box[j]};
            if(samples){
                for(int k=0;k<4;k++)samples[(3*n+c)*4+k]=static_cast<float>(f[k]);
                bins[n]=bin;
            }else {
                double residual=0.;
                for(int k=0;k<4;k++)residual+=f[k]*coef[4*bin+k];
                out[j]=static_cast<uint8_t>(std::clamp(std::nearbyint(p[j]+strength*residual),0.,255.));
            }
        }
        if(samples)n++;
    }
}
