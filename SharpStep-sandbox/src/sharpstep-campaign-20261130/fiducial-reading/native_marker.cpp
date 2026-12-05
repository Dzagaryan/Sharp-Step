// Four independent pinhole rays with the same geometry and bilinear texture equations
// as control_gs/scene.cpp. This specialization handles the 384-pixel image width.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <immintrin.h>

using Vec=__m256d;
static inline Vec splat(double x){return _mm256_set1_pd(x);}
static inline Vec blend(Vec a,Vec b,Vec take_b){return _mm256_blendv_pd(a,b,take_b);}
static inline Vec lt(Vec a,Vec b){return _mm256_cmp_pd(a,b,_CMP_LT_OQ);}
static inline Vec eq(Vec a,Vec b){return _mm256_cmp_pd(a,b,_CMP_EQ_OQ);}
static inline Vec le(Vec a,Vec b){return _mm256_cmp_pd(a,b,_CMP_LE_OQ);}
static inline Vec clamp_tick(Vec x){return _mm256_min_pd(splat(1.),_mm256_max_pd(splat(0.),x));}
// Static opaque matte planar printing in the native scene's local coordinates.
// params for each board: center, right, down, normal, measured physical side, black, white.
static thread_local int num_boards=0;
static thread_local const double* boards=nullptr;
static thread_local const uint8_t* art=nullptr;
extern "C" void set_boards(int n,const double* b,const uint8_t* p){num_boards=n;boards=b;art=p;}
static inline double dot3(const double*a,const double*b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
static inline void board_bounds(const double* lens,const double* pos,const double* rot,double box[6][4]){
 for(int i=0;i<num_boards;i++){
  const double*b=boards+15*i;double *o=box[i];o[0]=1e8;o[1]=-1e8;o[2]=1e8;o[3]=-1e8;
  for(int x:{-1,1})for(int y:{-1,1}){double d[3];for(int k=0;k<3;k++)d[k]=b[k]-pos[k]+b[12]*.625*(x*b[3+k]+y*b[6+k]);
   double f=d[0]*rot[0]+d[1]*rot[3]+d[2]*rot[6];if(f<=.01){o[0]=-1e6;o[1]=1e6;o[2]=-1e6;o[3]=1e6;continue;}
   double u=lens[2]-lens[0]*(d[0]*rot[1]+d[1]*rot[4]+d[2]*rot[7])/f;
   double v=lens[3]-lens[1]*(d[0]*rot[2]+d[1]*rot[5]+d[2]*rot[8])/f;
   o[0]=std::min(o[0],u-1);o[1]=std::max(o[1],u+1);o[2]=std::min(o[2],v-1);o[3]=std::max(o[3],v+1);
  }
 }
}
static inline void paint_markers(int x,int y,const double* pos,Vec ray[3],Vec best,double bounds[6][4],float channels[3][4]){
 for(int i=0;i<num_boards;i++){
  const double *edge=bounds[i];if(x+3<edge[0]||x>edge[1]||y<edge[2]||y>edge[3])continue;
  const double*b=boards+15*i,*normal=b+9;double d[3]={b[0]-pos[0],b[1]-pos[1],b[2]-pos[2]};
  alignas(32) double rays[3][4],depth[4];for(int k=0;k<3;k++)_mm256_store_pd(rays[k],ray[k]);_mm256_store_pd(depth,best);
  for(int j=0;j<4;j++){
   double r[3]={rays[0][j],rays[1][j],rays[2][j]};double den=dot3(r,normal);if(den<=1e-10)continue;
   double t=dot3(d,normal)/den;if(t<=0||t>=depth[j])continue;
   double v[3];for(int k=0;k<3;k++)v[k]=t*r[k]-d[k];
   int a=int(std::floor(5.+8*dot3(v,b+3)/b[12])),c=int(std::floor(5.+8*dot3(v,b+6)/b[12]));if(a<0||c<0||a>=10||c>=10)continue;
   float shade=art[100*i+10*c+a]?b[14]:b[13];for(int k=0;k<3;k++)channels[k][j]=shade;
   depth[j]=t;
  }
  best=_mm256_load_pd(depth);
 }
}

static inline void add_pose(int first,int end,int height,int width,const double* intrinsics,const double* pos,const double* rot,
 const double* bounds,const double* boxes,const unsigned char* texture,int tile,double* summed){
 const Vec zero=splat(0.),one=splat(1.),two=splat(2.),scale=splat(tile-1);
 // A convex box in front of the pinhole projects inside the union of its eight
 // corner bounds. The conservative two-pixel margin never removes a hit.
 double board_screen[6][4];board_bounds(intrinsics,pos,rot,board_screen);
 double screen[3][4];
 for(int b=0;b<3;b++){
  const double* box=boxes+6*b;double xmin=width,xmax=-1,ymin=height,ymax=-1;bool crossing=false;
  for(int corner=0;corner<8;corner++){
   double ray0=0,ray1=0,ray2=0;
   for(int k=0;k<3;k++){double d=box[k+((corner>>k)&1)*3]-pos[k];ray0+=rot[k*3]*d;ray1+=rot[k*3+1]*d;ray2+=rot[k*3+2]*d;}
   if(ray0<=1e-10){crossing=true;continue;}
   double u=intrinsics[2]-intrinsics[0]*ray1/ray0,v=intrinsics[3]-intrinsics[1]*ray2/ray0;
   xmin=std::min(xmin,u);xmax=std::max(xmax,u);ymin=std::min(ymin,v);ymax=std::max(ymax,v);
  }
  screen[b][0]=crossing?-1:xmin-2;screen[b][1]=crossing?width:xmax+2;
  screen[b][2]=crossing?-1:ymin-2;screen[b][3]=crossing?height:ymax+2;
 }
 for(int y=first;y<end;y++){
  double up=(intrinsics[3]-y)/intrinsics[1];
  for(int x=0;x<width;x+=4){
   Vec left=(splat(intrinsics[2])-_mm256_setr_pd(x,x+1,x+2,x+3))/splat(intrinsics[0]);
   Vec ray[3],inv[3],axis=zero,best=splat(1e20);
   for(int k=0;k<3;k++){
    ray[k]=splat(rot[3*k])+left*splat(rot[3*k+1])+splat(up*rot[3*k+2]);
    Vec sign=_mm256_and_pd(splat(-0.),ray[k]);
    Vec absray=_mm256_andnot_pd(splat(-0.),ray[k]);
    inv[k]=one/blend(ray[k],_mm256_or_pd(sign,splat(1e-14)),lt(absray,splat(1e-14)));
    Vec face=blend(splat(bounds[k]),splat(bounds[3+k]),lt(zero,ray[k]));
    Vec d=(face-splat(pos[k]))*inv[k];Vec hit=lt(d,best);
    axis=blend(axis,splat(k),hit);best=blend(best,d,hit);
   }
   Vec id=blend(splat(6.),two,_mm256_and_pd(eq(axis,zero),lt(zero,ray[0])));
   id=blend(id,one,_mm256_and_pd(eq(axis,two),lt(ray[2],zero)));
   for(int b=0;b<3;b++){
    if(x+3<screen[b][0] || x>screen[b][1] || y<screen[b][2] || y>screen[b][3])continue;
    const double* box=boxes+b*6;Vec near=splat(-1e20),far=best,face=zero;
    for(int k=0;k<3;k++){
     Vec a=splat(box[k]-pos[k])*inv[k];Vec e=splat(box[3+k]-pos[k])*inv[k];
     Vec lo=_mm256_min_pd(a,e);Vec hi=_mm256_max_pd(a,e);
     face=blend(face,splat(k),lt(near,lo));near=_mm256_max_pd(near,lo);far=_mm256_min_pd(far,hi);
    }
    Vec hit=_mm256_and_pd(lt(zero,near),_mm256_and_pd(le(near,far),lt(near,best)));
    best=blend(best,near,hit);axis=blend(axis,face,hit);id=blend(id,splat(b+3),hit);
   }
   Vec h0=splat(pos[0])+best*ray[0],h1=splat(pos[1])+best*ray[1],h2=splat(pos[2])+best*ray[2];
   const Vec axis0=eq(axis,zero),axis2=eq(axis,two);
   Vec h=blend(h0,h1,axis0),v=blend(h2,h1,axis2);
   Vec repeat=blend(splat(1.30),splat(.65),eq(id,one));
   Vec tx=(zero-h)*splat(tile)/repeat,ty=(zero-v)*splat(tile)/repeat;
   for(int b=0;b<3;b++){
    Vec boxmask=eq(id,splat(b+3));if(!_mm256_movemask_pd(boxmask))continue;
    const double* box=boxes+b*6;
    Vec hmax=blend(splat(box[3]),splat(box[4]),axis0),hmin=blend(splat(box[0]),splat(box[1]),axis0);
    Vec vmax=blend(splat(box[5]),splat(box[4]),axis2),vmin=blend(splat(box[2]),splat(box[1]),axis2);
    tx=blend(tx,clamp_tick((hmax-h)/(hmax-hmin))*scale,boxmask);
    ty=blend(ty,clamp_tick((vmax-v)/(vmax-vmin))*scale,boxmask);
   }
   const Vec isbox=_mm256_and_pd(le(splat(3.),id),le(id,splat(5.)));
   Vec shade=blend(one,blend(blend(splat(0.77f),splat(1.04f),axis2),one,axis0),isbox);
   __m128i ix=_mm256_cvttpd_epi32(_mm256_floor_pd(tx)), iy=_mm256_cvttpd_epi32(_mm256_floor_pd(ty));
   __m128 fx=_mm256_cvtpd_ps(tx-_mm256_floor_pd(tx)),fy=_mm256_cvtpd_ps(ty-_mm256_floor_pd(ty));
   const __m128i imask=_mm_set1_epi32(tile-1),i1=_mm_set1_epi32(1),widthv=_mm_set1_epi32(tile);
   __m128i mx0=_mm_and_si128(ix,imask),mx1=_mm_and_si128(_mm_add_epi32(ix,i1),imask);
   __m128i my0=_mm_mullo_epi32(_mm_and_si128(iy,imask),widthv),my1=_mm_mullo_epi32(_mm_and_si128(_mm_add_epi32(iy,i1),imask),widthv);
   __m128i objects=_mm256_cvttpd_epi32(id);
   __m128i base=_mm_mullo_epi32(_mm_sub_epi32(objects,i1),_mm_set1_epi32(tile*tile));
   auto pixels=[&](__m128i xidx,__m128i yidx){
    __m128i texel=_mm_add_epi32(base,_mm_add_epi32(xidx,yidx));
    __m128i byte=_mm_mullo_epi32(texel,_mm_set1_epi32(3));
    // Gather four bytes starting one byte before the desired RGB, so even
    // the last texel is bounded. The global first texel starts at byte zero.
    __m128i addr=_mm_max_epi32(_mm_setzero_si128(),_mm_sub_epi32(byte,i1));
    __m128i shift=_mm_and_si128(_mm_cmpgt_epi32(texel,_mm_setzero_si128()),_mm_set1_epi32(8));
    return _mm_srlv_epi32(_mm_i32gather_epi32(reinterpret_cast<const int*>(texture),addr,1),shift);
   };
   __m128i aa=pixels(mx0,my0),ab=pixels(mx1,my0),ba=pixels(mx0,my1),bb=pixels(mx1,my1);
   __m128 factor=_mm_div_ps(_mm256_cvtpd_ps(shade),_mm_set1_ps(255.f));
   alignas(16) float channels[3][4];
   for(int ch=0;ch<3;ch++){
    auto component=[&](__m128i vals){return _mm_cvtepi32_ps(_mm_and_si128(_mm_srl_epi32(vals,_mm_cvtsi32_si128(8*ch)),_mm_set1_epi32(255)));};
    __m128 va=component(aa), vb=component(ba);
    __m128 top=va+fx*(component(ab)-va),bot=vb+fx*(component(bb)-vb);
    __m128 color=_mm_max_ps(_mm_setzero_ps(),_mm_min_ps(_mm_set1_ps(1.f),(top+fy*(bot-top))*factor));
    _mm_store_ps(channels[ch],color);
   }
   paint_markers(x,y,pos,ray,best,board_screen,channels);
   int index=y*width+x;
   for(int j=0;j<4;j++)for(int k=0;k<3;k++)summed[(index+j)*3+k]+=static_cast<double>(channels[k][j])*(1.0/48.0);
  }
 }
}

extern "C" void add_group(int first, int end, int height, int width,
                         int n, int tile, const double* intrinsics,
                         const double* positions, const double* rotations,
                         const double* bounds, const double* boxes,
                         const unsigned char* go, const unsigned char* stop,
                         const unsigned char* material, double* summed) {
    for (int i=0; i<n; ++i) {
        add_pose(first, end, height, width, intrinsics, positions+3*i,
                 rotations+9*i, bounds, boxes, material[i]?stop:go, tile, summed);
    }
}
