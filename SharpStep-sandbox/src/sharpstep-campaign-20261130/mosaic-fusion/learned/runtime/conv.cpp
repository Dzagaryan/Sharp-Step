#include <immintrin.h>
#include <algorithm>
#include <cstdint>
#include <cmath>

constexpr int W=192,H=108,C=24;
using V=__m256;
inline V load(const float* x){return _mm256_loadu_ps(x);}
inline V act(V x){return _mm256_max_ps(x,_mm256_mul_ps(x,_mm256_set1_ps(.1f)));}
inline void mac3(V& a,V& b,V& c,float scalar,const float* w){V x=_mm256_set1_ps(scalar);a=_mm256_fmadd_ps(x,load(w),a);b=_mm256_fmadd_ps(x,load(w+8),b);c=_mm256_fmadd_ps(x,load(w+16),c);}
inline void store3(float* p,V a,V b,V c){_mm256_storeu_ps(p,act(a));_mm256_storeu_ps(p+8,act(b));_mm256_storeu_ps(p+16,act(c));}
extern "C" void apply(const float* x,int in,const float* e,const float* eb,const float* w1,const float* b1,
 const float* w2,const float* b2,const float* d1,const float* d2,const float* db,
 float* h,float* u,float* v,float* out){
 for(int i=0;i<W*H;++i){V a=load(eb),b=load(eb+8),c=load(eb+16);
  for(int j=0;j<in;++j)mac3(a,b,c,x[i*in+j],e+j*C);
  store3(h+i*C,a,b,c);}
 for(int y=0;y<H;++y)for(int col=0;col<W;++col){V a=load(b1),b=load(b1+8),c=load(b1+16);
  for(int dy=-1;dy<=1;++dy){int yy=y+dy;if((unsigned)yy>=H)continue;
   for(int dx=-1;dx<=1;++dx){int xx=col+dx;if((unsigned)xx>=W)continue;
    int k=(dy+1)*3+dx+1;const float* p=h+(yy*W+xx)*C;const float* w=w1+k*C*C;
    for(int j=0;j<C;++j)mac3(a,b,c,p[j],w+j*C);}}
  store3(u+(y*W+col)*C,a,b,c);}
 for(int y=0;y<H;++y)for(int col=0;col<W;++col){V a=load(b2),b=load(b2+8),c=load(b2+16);
  for(int dy=-1;dy<=1;++dy){int yy=y+dy;if((unsigned)yy>=H)continue;
   for(int dx=-1;dx<=1;++dx){int xx=col+dx;if((unsigned)xx>=W)continue;
    int k=(dy+1)*3+dx+1;const float* p=u+(yy*W+xx)*C;const float* w=w2+k*3*8*8;
    for(int j=0;j<8;++j){a=_mm256_fmadd_ps(_mm256_set1_ps(p[j]),load(w+j*8),a);
     b=_mm256_fmadd_ps(_mm256_set1_ps(p[j+8]),load(w+64+j*8),b);
     c=_mm256_fmadd_ps(_mm256_set1_ps(p[j+16]),load(w+128+j*8),c);}}}
  store3(v+(y*W+col)*C,a,b,c);}
 for(int i=0;i<W*H;++i){V a=load(db),b=load(db+8);
  for(int j=0;j<C;++j){V p=_mm256_set1_ps(h[i*C+j]),q=_mm256_set1_ps(v[i*C+j]);const float* wa=d1+16*j;const float* wb=d2+16*j;
   a=_mm256_fmadd_ps(p,load(wa),a);b=_mm256_fmadd_ps(p,load(wa+8),b);
   a=_mm256_fmadd_ps(q,load(wb),a);b=_mm256_fmadd_ps(q,load(wb+8),b);}
  _mm256_storeu_ps(out+i*12,a);_mm_storeu_ps(out+i*12+8,_mm256_castps256_ps128(b));}
}
